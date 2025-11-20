import polars as pl
import numpy as np
import itertools
from tqdm import tqdm

from utilities import cartesian_product, balance_df

def generate_onehot_vectors(n):
    """
    One-hot vectors generation
    """
    elements    = {"element": [*[f"{i}" for i in range(n)]]}
    encodings   = pl.DataFrame(elements).to_dummies().to_numpy().tolist()
    encodings.append([0]*n) # Undefined element
    return encodings

def generate_cells(shapes, colours):
    cells   = cartesian_product(shapes, colours)
    return cells

def validate_cells(cells):
    is_valid    = list()
    for shape, colour in cells:
        if sum(shape)>0:
            is_valid.append(1)
        elif sum(shape)==0 and sum(colour)==0:
            is_valid.append(1)
        else:
            is_valid.append(0)
    return is_valid

def validate_analogies(analogies):
    # TODO: rethink the way to evaluate analogies
    # This one goes as long as tf != ft
    is_valid    = []
    for (a, b), (c, d) in tqdm(analogies, desc="Evaluating analogies"):
        diff_ab = np.array(a) - np.array(b)
        diff_cd = np.array(c) - np.array(d)
        eq_abcd = set(diff_ab == diff_cd)
        if False in eq_abcd:
            is_valid.append(0)
        else:
            is_valid.append(1)
    return is_valid
        

def generate_images(cells, flatten=True, validate=True):
    if validate:
        is_valids   = validate_cells(cells)
        cell_valids = list(zip(cells, is_valids))
        valid_cells = [cell for cell,valid in cell_valids if valid]
    else:
        valid_cells = cells
    images      = list(itertools.product(*[valid_cells]*4))
    if flatten:
        flattened_cells = list()
        for image in images:
            semi_flat   = [item for corner in image for item in corner]
            flattened_cells.append([item for _ in semi_flat for item in _])
        return flattened_cells
    return images


def generate_analogies(n_shapes, n_colours, n_images, seed=14) -> pl.DataFrame:
    # For reproduction purposes
    np.random.seed(seed)
    shapes  = generate_onehot_vectors(n_shapes)
    colours = generate_onehot_vectors(n_colours)
    cells   = generate_cells(shapes, colours)
    images  = generate_images(cells)
    # Get a subset of images
    rand_idx    = np.random.randint(0, len(images), n_images)
    rand_images = [images[idx] for idx in rand_idx]
    # Generate pairs
    pairs   = list(itertools.product(*[rand_images]*2))
    #   and analogies
    analogies   = list(itertools.product(*[pairs]*2))
    #   then flatten them to get a single vector
    fanalogies  = [p1[0]+p1[1]+p2[0]+p2[1] for p1,p2 in tqdm(analogies, desc="Flattening analogies")]
    #   and see if they are valid analogies or not
    valids      = validate_analogies(analogies) 
    return pl.DataFrame([valids, fanalogies], schema=["is_valid","analogy"])