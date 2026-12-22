import os
import pandas as pd
from pathlib import Path
import logging
from multiprocessing.dummy import Pool as ThreadPool
import numpy as np
import re
import tempfile
from collections import Counter
from Bio.PDB import PDBIO
from Bio.PDB import PDBParser, Select, PDBIO
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import MolToImage
from rdkit.Chem.Draw import rdMolDraw2D # You'll need this for MolDraw2DCairo/SVG
from rdkit.Chem.Draw.rdMolDraw2D import MolDrawOptions
from rdkit import RDLogger

from structurezyme.steps.step import Step
from structurezyme.utils.helpers import iter_substrates

RDLogger.DisableLog('rdApp.warning')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Dictionary to map residue names to their relevant atoms for catalysis or binding
atom_selection = {
    'CYS': ['SG'],         # Thiol group — nucleophile
    'SER': ['OG'],         # Hydroxyl group — nucleophile
    'THR': ['OG1'],        # Secondary hydroxyl — nucleophile
    'TYR': ['OH'],         # Phenolic hydroxyl — acid/base or H-bond donor/acceptor
    'ASP': ['OD1'],        # Carboxylate — acid/base
    'GLU': ['OE1'],        # Carboxylate — acid/base
    'HIS': ['ND1'],        # Imidazole nitrogens — acid/base catalysis, H-bonding
    'LYS': ['NZ'],         # Terminal amine — nucleophile, acid/base
    'ARG': ['CZ'],         # Guanidinium — often stabilizes charges or binds anions
    'ASN': ['ND2'],        # Amide nitrogen — can form H-bonds
    'GLN': ['NE2'],        # Amide nitrogen — similar to ASN
    'TRP': ['NE1'],        # Indole nitrogen — H-bond donor/acceptor
    'MET': ['SD'],         # Thioether — occasionally involved in redox
    'PRO': ['N'],          # Backbone nitrogen — sometimes key in transition states
    'ALA': [],             # Non-polar, not typically catalytic
    'VAL': [],             # Non-polar
    'LEU': [],             # Non-polar
    'ILE': [],             # Non-polar
    'PHE': [],             # Aromatic, non-polar
    'GLY': []              # No side chain; may participate via backbone flexibility
}

def _suffix_keys(result: dict, idx) -> dict:
    """Append ``_s{idx}`` to every key of a per-substrate result dict.

    idx None -> returned unchanged (single-substrate / off mode).
    """
    if idx is None:
        return result
    return {f"{k}_s{idx}": v for k, v in result.items()}

def load_pdb_structure(pdb_filepath):
    """
    Loads a PDB structure from a given file path.
    """
    pdb_parser = PDBParser(QUIET=True)
    try:
        structure = pdb_parser.get_structure("prot", pdb_filepath)
        return structure
    except Exception as e:
        raise IOError(f"Error loading PDB structure from {pdb_filepath}: {e}")

def strip_explicit_hydrogens(mol):
    """Remove every hydrogen atom (any degree, incl. orphan degree-0 H).

    FastRelaxed (Rosetta) PDBs carry explicit ligand hydrogens, and Rosetta
    can emit orphan H atoms far from their parent; Chem.RemoveHs keeps
    degree-0 hydrogens by default, so those survive into the heavy-atom
    graph handed to AllChem.AssignBondOrdersFromTemplate and break the
    match ("No matching found"). Dropping H atoms unconditionally by atomic
    number guarantees a clean heavy-atom graph on both raw and FastRelaxed
    PDBs. Returns None for None input.
    """
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    for idx in reversed(range(rw.GetNumAtoms())):
        if rw.GetAtomWithIdx(idx).GetAtomicNum() == 1:
            rw.RemoveAtom(idx)
    return rw.GetMol()

def normalize_optional_smiles(value):
    """None/NaN/pd.NA/empty-ish input -> None; otherwise stripped string.

    pandas ``NaN``/``pd.NA`` pass ``is not None`` checks, and RDKit raises
    an opaque boost "No registered converter ... from NoneType" TypeError
    when they reach Chem.MolFromSmiles/MolFromSmarts. Normalizing first
    keeps the whole-ligand fallbacks in control of the failure mode.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    return s if s else None

_STANDARD_AMINO_ACIDS = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS',
    'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP',
    'TYR', 'VAL', 'MSE', 'SEC', 'PYL',
}

_WATER_RESNAMES = {'HOH', 'WAT', 'DOD', 'H2O', 'SOL', 'TIP', 'TIP3'}

def _residue_element_counts(residue):
    """Heavy-atom element Counter for one Biopython residue."""
    counts = Counter()
    for atom in residue.get_atoms():
        element = getattr(atom, 'element', None)
        if not element:
            element = ''.join(c for c in atom.name if c.isalpha())[:1]
        element = element.strip().upper()
        if element and element != 'H':
            counts[element] += 1
    return counts

def _best_ligand_resname(structure, ligand_smiles):
    """Pick the non-protein, non-water residue name best matching the SMILES.

    FastRelaxed PDBs rename ligands from the generic 'LIG' to codes like
    'X01'/'Z01', so selecting by a hardcoded residue name silently extracts
    nothing. Instead, every residue that is not a standard amino acid (and
    not water) is scored by heavy-atom element composition against the
    substrate SMILES, and the closest match wins.
    """
    ref = Chem.MolFromSmiles(ligand_smiles) if ligand_smiles else None
    ref_counts = Counter()
    if ref is not None:
        for atom in ref.GetAtoms():
            if atom.GetAtomicNum() != 1:
                ref_counts[atom.GetSymbol()] += 1

    best_resname, best_dist = None, None
    for residue in structure.get_residues():
        resname = residue.get_resname().strip()
        if not resname or resname in _STANDARD_AMINO_ACIDS or resname in _WATER_RESNAMES:
            continue
        counts = _residue_element_counts(residue)
        if not counts:
            continue
        keys = set(counts) | set(ref_counts)
        num = sum(abs(counts.get(k, 0) - ref_counts.get(k, 0)) for k in keys)
        den = sum(counts.get(k, 0) + ref_counts.get(k, 0) for k in keys)
        dist = 0.0 if den == 0 else num / den
        if best_dist is None or dist < best_dist:
            best_resname, best_dist = resname, dist
    return best_resname

def extract_ligand_from_pdb(structure, ligand_smiles, ligand_resname = None):
    """
    Extracts a ligand from a Biopython structure and saves it to a temporary
    PDB file. With ligand_resname=None (default), the non-protein, non-water
    residue whose heavy-atom element composition best matches ligand_smiles
    is selected, so FastRelax-renamed ligands (X01/Z01/...) are found as
    well as the generic 'LIG'.
    Loads ligand from a PDB file into RDKit, strips the explicit hydrogens
    that FastRelaxed PDBs carry, then assigns bond orders from a provided
    SMILES template to ensure correct chemical perception.
    """
    if ligand_resname is None:
        ligand_resname = _best_ligand_resname(structure, ligand_smiles)
        if ligand_resname is None:
            raise ValueError("No non-protein ligand residue found in structure.")

    class LigandSelect(Select):
        def accept_residue(self, residue):
            return residue.get_resname().strip() == ligand_resname

    io = PDBIO()
    io.set_structure(structure)

    temp_pdb = tempfile.NamedTemporaryFile(delete=False, suffix=".pdb")
    io.save(temp_pdb.name, LigandSelect())

    # Load the PDB ligand into RDKit; explicit (Rosetta) hydrogens are
    # stripped below so the heavy-atom graph matches the SMILES template.
    pdb_mol = Chem.MolFromPDBFile(temp_pdb.name, sanitize=False, removeHs=False)
    if pdb_mol is None or pdb_mol.GetNumAtoms() == 0:
        raise ValueError("Failed to parse ligand PDB with RDKit.")

    # Create template molecule from SMILES
    template_mol = Chem.MolFromSmiles(ligand_smiles) if ligand_smiles else None
    if template_mol is None:
        raise ValueError(f"Could not parse SMILES for template: {ligand_smiles}")

    # Assign bond orders from the template to the heavy-atom PDB molecule
    pdb_heavy = strip_explicit_hydrogens(pdb_mol)
    try:
        ligand_mol = AllChem.AssignBondOrdersFromTemplate(template_mol, pdb_heavy)
    except Exception as e:
        logger.warning(f"Error assigning bond orders from template: {e}")
        logger.warning("Proceeding with PDB-parsed molecule (may have incorrect bond orders/valency).")
        ligand_mol = pdb_heavy # Fallback if assignment fails

    return ligand_mol

def _whole_ligand_coordinates(mol):
    """
    Coordinates of every heavy atom of the ligand, keyed as a single
    pseudo-substructure. Used when no substrate moiety SMARTS is given.
    """
    if mol is None or mol.GetNumConformers() == 0:
        return {}
    conf = mol.GetConformer()
    atoms = []
    for idx in range(mol.GetNumAtoms()):
        if mol.GetAtomWithIdx(idx).GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(idx)
        atoms.append({
            'atom': mol.GetAtomWithIdx(idx).GetSymbol(),
            'coords': (pos.x, pos.y, pos.z)
        })
    return {'whole_ligand': atoms}

def find_substructure_coordinates(mol, smarts_pattern, atom_to_get_coords_idx=0):
    """
    Finds substructure matches for a given SMARTS pattern in an RDKit molecule
    and returns the 3D coordinates of a specified atom within each match.
    The atom_idx for the carbonyl C and the phosphate atom are 0. 
    """

    coords_dict = {}

    if mol.GetNumConformers() == 0:
        logger.warning("Ligand molecule has no 3D conformers. Cannot get coordinates.")
        return {}

    # Compile SMARTS pattern
    pattern = Chem.MolFromSmarts(smarts_pattern)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern: {smarts_pattern}")
    
    matches = mol.GetSubstructMatches(pattern)
    label = smarts_pattern
    coords_dict[label] = []

    if not matches: 
        logger.warning(f"There was no match found for the SMARTS {smarts_pattern}")
        return coords_dict 

    for match in matches: 
        if atom_to_get_coords_idx >= len(match):
            logger.warning(f"Index {atom_to_get_coords_idx} out of range in match {match}")
            continue

        atom_idx = match[atom_to_get_coords_idx]
        atom = mol.GetAtomWithIdx(atom_idx)
        conf = mol.GetConformer()
        pos = conf.GetAtomPosition(atom_idx)

        coords_dict[label].append({
            'atom': atom.GetSymbol(),
            'coords': (pos.x, pos.y, pos.z)
        })

    return coords_dict

def get_squidly_residue_atom_coords(pdb_path: str, residue_id_str: str):
    '''    
    Extracts the 3D coordinates of all atoms in specified residues from a PDB file.
    residue_id_str (str): Residue IDs as a pipe-separated string (e.g. '10|25|33'), indexed from 0.
    Returns: Dictionary where keys are residue identifiers (e.g. 'LYS_26') and values are lists of atom info.
    '''
    # Convert residue string IDs from 0-indexed to 1-indexed PDB format
    residue_ids_raw = residue_id_str.split('|')
    residue_ids = []
    for rid in residue_ids_raw:
        rid_stripped = rid.strip()
        if rid_stripped.lower() in ('nan', '', None):
            continue
        try:
            residue_ids.append(int(rid_stripped) + 1)
        except (ValueError, TypeError):
            continue

    matching_residues = {}

    with open(pdb_path, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                res_name = line[17:20].strip()
                res_id = int(line[22:26].strip())
                atom_name = line[12:16].strip()

                if res_id in residue_ids:
                    key = f"{res_name}_{res_id}"
                    if key not in matching_residues:
                        matching_residues[key] = []

                    x = float(line[30:38]) # Residue name
                    y = float(line[38:46]) # Residue number 
                    z = float(line[46:54])  # Atom name

                    matching_residues[key].append({
                        'atom': atom_name,
                        'coords': (x, y, z)
                    })

    return matching_residues

def filter_residue_atoms(residue_atom_dict, atom_selection_map = atom_selection):
    """
    Filters the atom coordinates of specific atoms for each residue type.
    Inputs:
        residue_atom_dict (dict): Output from get_squidly_residue_atom_coords().
        atom_selection_map (dict): Mapping from residue name to atom name to extract.
    Returns: Dictionary of filtered atoms per residue.
    """
    filtered = {}

    for residue_key, atoms in residue_atom_dict.items():
        res_name, res_id = residue_key.split('_')

        # Only proceed if this residue type is in our selection map
        if res_name in atom_selection_map:
            ligand_atoms = atom_selection_map[res_name]
            for atom in atoms:
                if atom['atom'] in ligand_atoms:
                    if residue_key not in filtered:
                        filtered[residue_key] = []
                    filtered[residue_key].append(atom)

    return filtered

def find_min_distance(ester_dict, squidly_dict): 
    """
    Find the minimum distance between any ester atom (from multiple ester substructures)
    and any nucleophile atom (e.g. from squidly).
    """
    min_dist = float('inf')
    closest_info = None

    for ester_label, ester_atoms in ester_dict.items():
        for ester_atom in ester_atoms:
            coord1 = np.array(ester_atom['coords'])
            lig_atom = ester_atom['atom']

            for nuc_res, nuc_atoms in squidly_dict.items():
                for nuc_atom in nuc_atoms:
                    coord2 = np.array(nuc_atom['coords'])
                    dist = np.linalg.norm(coord1 - coord2)


                    if dist < min_dist:
                        min_dist = dist
                        closest_info = {
                            'ligand_atom': lig_atom,
                            'ligand_substructure': ester_label,
                            'ligand_coords': coord1,  
                            'nuc_res': nuc_res,
                            'nuc_atom': nuc_atom['atom'],
                            'nuc_coords': coord2,     
                            'distance': dist
                        }

    return closest_info

def find_min_distance_per_squidly(ester_dict, squidly_dict):
    closest_by_residue = {}

    for nuc_res, nuc_atoms in squidly_dict.items():
        min_dist = float('inf')
        closest_info = None

        for nuc_atom in nuc_atoms:
            coord2 = np.array(nuc_atom['coords'])

            for ester_label, ester_atoms in ester_dict.items():
                for ester_atom in ester_atoms:
                    coord1 = np.array(ester_atom['coords'])
                    dist = np.linalg.norm(coord1 - coord2)

                    if dist < min_dist:
                        min_dist = dist
                        closest_info = {
                            'ligand_atom': ester_atom['atom'],
                            'ligand_substructure': ester_label,
                            'ligand_coords': coord1,
                            'nuc_res': nuc_res,
                            'nuc_atom': nuc_atom['atom'],
                            'nuc_coords': coord2,
                            'distance': dist
                        }

        if closest_info:
            closest_by_residue[nuc_res] = closest_info

    return closest_by_residue

def get_all_nucs_atom_coords(pdb_path: str):
    """
    Extracts all nucleophilic residues (Ser, Cys) from a PDB file.
    Returns a dictionary with residue names as keys and lists of their atom coordinates.
    """
    nucs = ["SER", "CYS"]
    matching_residues = {}

    with open(pdb_path, 'r') as f:
        for line in f:
            if line.startswith(('ATOM')):
                res_name = line[17:20].strip()
                res_id = line[22:26].strip()
                atom_name = line[12:16].strip()

                
                if res_name == "SER" and atom_name == "OG":
                    # For SER, we are interested in the OG atom
                    key = f"{res_name}_{res_id}"
                    if key not in matching_residues:
                        matching_residues[key] = []

                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])

                    matching_residues[key].append({
                        'atom': atom_name,
                        'coords': (x, y, z)
                    })
                
                elif res_name == "CYS" and atom_name == "SG":
                    # For CYS, we are interested in the SG atom
                    key = f"{res_name}_{res_id}"
                    if key not in matching_residues:
                        matching_residues[key] = []

                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])

                    matching_residues[key].append({
                        'atom': atom_name,
                        'coords': (x, y, z)
                    })

    return matching_residues

def filter_nucleophilic_residues(residue_atom_dict):
    """
    Filters input residues and returns only those that contain known nucleophilic atoms as a dictionary.

    """
    allowed_resnames = {'SER', 'CYS', 'TYR', 'HIS', 'LYS', 'GLU'}
    filtered = {}

    for residue_id, atoms in residue_atom_dict.items():
        res_name, _ = residue_id.split('_', 1)
        if res_name in allowed_resnames:
            filtered[residue_id] = atoms

    return filtered

def calculate_residue_ligand_distance(ligand_group_dict, residue_dict): 
    """
    Calculates distance between any atom of interest (from the ligand group) and any catalytic residue (e.g. from squidly prediction).
    If the ligand dictionary contains multiple substructures, it will return the closest distance.
    """
    min_dist = float('inf')
    closest_info = None

    for residues, residue_atoms in residue_dict.items():
        for nuc_atom in residue_atoms:
            coord_res = np.array(nuc_atom['coords'])
            residue_atom = nuc_atom['atom']

            for ligand_label, ligand_atoms in ligand_group_dict.items():
                for target_atom in ligand_atoms:
                    coord_target = np.array(target_atom['coords'])
                    lig_atom = target_atom['atom']

                    dist = np.linalg.norm(coord_res - coord_target)

                    if dist < min_dist:
                        min_dist = dist
                        closest_info = {
                            'ligand_atom': lig_atom,
                            'ligand_substructure': ligand_label,
                            'ligand_coords': coord_target,  
                            'nuc_res': residues,
                            'nuc_atom': residue_atom,
                            'nuc_coords': coord_res,     
                            'distance': dist
                        }
    return closest_info

def calculate_dihedral_angle(p1, p2, p3, p4):
    """
    Calculates the dihedral angle between four 3D points.
    Returns the angle in degrees.
    """
    b0 = -1.0 * (np.array(p2) - np.array(p1))
    b1 = np.array(p3) - np.array(p2)
    b2 = np.array(p4) - np.array(p3)

    # Normalize b1 so that it does not influence magnitude of vector
    b1 /= np.linalg.norm(b1)

    # Orthogonal vectors
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)

    return np.degrees(np.arctan2(y, x))

def calculate_burgi_dunitz_angle(atom_nu_coords, atom_c_coords, atom_o_coords):
    """
    Calculates the Bürgi-Dunitz angle. Defined by the nucleophilic atom (Nu),
    the electrophilic carbonyl carbon (C), and one of the carbonyl oxygen atoms (O).
    """
    # Vectors from carbonyl carbon to nucleophile and to carbonyl oxygen
    vec_c_nu = atom_nu_coords - atom_c_coords
    vec_c_o = atom_o_coords - atom_c_coords

    # Calculate the dot product
    dot_product = np.dot(vec_c_nu, vec_c_o)

    # Calculate the magnitudes of the vectors
    magnitude_c_nu = np.linalg.norm(vec_c_nu)
    magnitude_c_o = np.linalg.norm(vec_c_o)

    # Calculate the cosine of the angle
    cos_angle = dot_product / (magnitude_c_nu * magnitude_c_o)

    # Ensure cos_angle is within valid range [-1, 1] to prevent arccos errors due to floating point inaccuracies
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    # Calculate the angle in radians and then convert to degrees
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)

    return angle_deg


class EsteraseGeometricFiltering(Step):

    def __init__(self, preparedfiles_dir: str = '',  output_dir: str= ''):
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.preparedfiles_dir = Path(preparedfiles_dir)


    def __execute(self, df: pd.DataFrame, tmp_dir: str) -> list:

        if not self.preparedfiles_dir.exists():
            raise FileNotFoundError(f"Directory does not exist: {self.preparedfiles_dir}")
        
        results = []

        for _, row in df.iterrows():
            entry_name = row['Entry']
            docked_structure_name = row['docked_structure'] # docked_structure
            substrate_smiles = row['substrate_smiles']
            substrate_moiety = row['substrate_moiety']
            row_result = {}

            # Missing prepared PDB = upstream pipeline failure. Check BEFORE the
            # try block so the raise is not swallowed into an empty result row.
            pdb_file = Path(self.preparedfiles_dir / f"{docked_structure_name}.pdb")
            if not pdb_file.exists():
                raise FileNotFoundError(
                    f"Prepared PDB not found for {docked_structure_name}: {pdb_file}"
                )

            default_result = {
                'distance_ligand_to_closest_nuc': None,
                'Bürgi–Dunitz_angle_to_closest_nucleophile': None
            }

            def _analyze(sub_smiles, sub_moiety):
                r = {}
                sub_smiles = normalize_optional_smiles(sub_smiles)
                sub_moiety = normalize_optional_smiles(sub_moiety)
                try:
                    if sub_smiles is None:
                        logger.warning(
                            f"Skipping {entry_name}: empty substrate SMILES; "
                            f"cannot identify the ligand."
                        )
                        r.update(default_result)
                        return r

                    # Load full PDB structure
                    logger.info(f"Processing PDB file: {pdb_file.name}")
                    protein_structure = load_pdb_structure(pdb_file)

                    # Extract ligand atoms from PDB
                    extracted_ligand_atoms = extract_ligand_from_pdb(protein_structure, sub_smiles)

                    # Find coordinates of chemical moiety of interest of the
                    # ligand; a missing moiety SMARTS falls back to using all
                    # ligand heavy atoms instead of raising into the row error
                    # handler (pandas NaN used to reach RDKit as None and die
                    # with a boost converter TypeError).
                    if sub_moiety is None:
                        logger.warning(
                            f"No substrate moiety given for {entry_name}; "
                            f"using whole-ligand atoms."
                        )
                        ligand_coords = _whole_ligand_coordinates(extracted_ligand_atoms)
                    else:
                        # carbonyl C and phosphate atom are both at index 0
                        ligand_coords = find_substructure_coordinates(
                            extracted_ligand_atoms, sub_moiety, atom_to_get_coords_idx=0)

                    if (not ligand_coords or not isinstance(ligand_coords, dict)
                            or not any(atoms for atoms in ligand_coords.values())):
                        logger.warning(f"No coordinates found that match the SMARTS pattern in {entry_name}.")
                        r.update(default_result)
                        return r

                    # --- Find closest nucleophile overall
                    all_nucleophiles_coords = get_all_nucs_atom_coords(pdb_file) # Get all nucleophilic residues atom coordinates
                    closest_distance = find_min_distance(ligand_coords, all_nucleophiles_coords) # Compute smallest distances between all nucleophilic residues and ligand

                    if closest_distance:
                        closest_nuc_dict = {closest_distance['nuc_res']: closest_distance['distance']}
                        r['distance_ligand_to_closest_nuc'] = closest_nuc_dict

                except Exception as e:
                    logger.error(f"Error processing {entry_name}: {e}")
                    r.update(default_result)
                return r

            # Multi-substrate (together mode): iterate the packed
            # substrate_smiles and emit suffixed per-substrate result keys,
            # matching GeneralGeometricFiltering.
            subs = iter_substrates(row)
            if len(subs) <= 1:
                row_result.update(_analyze(substrate_smiles, substrate_moiety))
            else:
                for i, (s_smiles, _s_name, s_moiety) in enumerate(subs):
                    row_result.update(_suffix_keys(_analyze(s_smiles, s_moiety), i))

            results.append(row_result)

        return results
    

    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.output_dir:
            logger.warning("No output directory provided")
            return df

        results = self.__execute(df, self.output_dir)        
        results_df = pd.DataFrame(results) # Convert list of row-dictionaries to df       
        output_df = pd.concat([df.reset_index(drop=True), results_df], axis=1) # Merge with input df

        return output_df