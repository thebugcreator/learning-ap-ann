import polars as pl


def cartesian_product(a:list, b:list) -> list:
    results = list()
    for ap in a:
        for bp in b:
            results.append([ap,bp])
    return results

def refine_directory_path(path:str) -> str:
    if path[-1] != "/":
        path    =  f"{path}/"
    return path

def check_path(path:str):
    from pathlib import Path
    path    = refine_directory_path(path)
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def clean_dir(path:str):
    from pathlib import Path
    Path(path).mkdir(parents=True, exist_ok=True)
    for file in Path(path).glob("*"):
        if file.is_file():
            file.unlink()


def get_files_from_directory(path:str, extension:str) -> list:
    import glob
    path    = refine_directory_path(path)
    all_files   = glob.glob(path + extension)
    return all_files

def balance_df(input_df:pl.DataFrame, on:str, seed=14):
    classes = input_df.select(on).unique().to_series()
    count   = sorted([input_df.filter(pl.col(on)==item).shape[0] for item in classes])[0]
    return pl.concat([input_df.filter(pl.col(on)==item).sample(count, seed=seed) for item in classes], how="vertical")

def sample_df_by_class(input_df:pl.DataFrame, on:str, n:int, seed=14):
    classes = input_df.select(on).unique().to_series()
    results = []
    for _class in classes:
        candidates  = input_df.filter(pl.col(on)==_class)
        if candidates.shape[0] > n:
            candidates  = candidates.sample(n, seed=seed)
        results.append(candidates)
    return pl.concat(results, how="vertical")

