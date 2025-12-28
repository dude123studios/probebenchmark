import typer

app = typer.Typer(no_args_is_help=True)
datasets_app = typer.Typer(help="Work with datasets")
probe_app = typer.Typer(help="Work with probe")
app.add_typer(datasets_app, name="datasets")
app.add_typer(probe_app, name="probe")

@datasets_app.command("list")
def datasets_list():
    from confidence.datasets.registry import list_datasets

    names = list_datasets()
    for n in names:
        typer.echo(n)

@datasets_app.command("load")
def datasets_load(dataset_id: str, n: int | None = None, seed: int = 42, cache_root: str = "data/raw", out_root: str = "data/canonical"):
    from confidence.datasets.load import load_dataset

    load_dataset(dataset_id, n=n, seed=seed, cache_root=cache_root, out_root=out_root)

@app.command("generate")
def generate(dataset_id: str, model_id: str, cache_dir: str, data_root_dir: str = "data"):
    from confidence.pipelines.generate import generate as generate_fn
    from confidence.backends.base import BackendConfig

    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    generate_fn(dataset_id, backend_config, data_root_dir=data_root_dir)

@app.command("summarize")
def summarize(dataset_id: str, model_id: str, cache_dir: str, data_root_dir: str = "data"):
    from confidence.pipelines.summarize import summarize as summarize_fn
    from confidence.backends.base import BackendConfig

    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    summarize_fn(dataset_id, backend_config, data_root_dir=data_root_dir)

@app.command("evaluate")
def evaluate(dataset_id: str, model_id: str, cache_dir: str, data_root_dir: str = "data"):
    from confidence.pipelines.evaluate import evaluate as evaluate_fn
    from confidence.backends.base import BackendConfig

    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    evaluate_fn(dataset_id, backend_config, data_root_dir=data_root_dir)

@app.command("confidence")
def confidence(dataset_id: str, confidence_ids: list[str], model_id: str, cache_dir: str, data_root_dir: str = "data"):
    from confidence.pipelines.confidence import confidence as confidence_fn
    from confidence.backends.base import BackendConfig

    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    for confidence_id in confidence_ids:
        confidence_fn(dataset_id, confidence_id, backend_config, data_root_dir=data_root_dir)

@app.command("calibration")
def calibration(dataset_id: str, confidence_id: str, data_root_dir: str = "data"):
    from confidence.pipelines.calibration import calibration as calibration_fn
    calibration_fn(dataset_id, confidence_id, data_root_dir)

@app.command("hidden_states")
def hidden_states(dataset_id: str, model_id: str, cache_dir: str, max_length: int = 4096, select_layer: int = 48, mode: str = "average", confidence_id: str = "frequency", data_root_dir: str = "data"):
    from confidence.pipelines.hidden_states import hidden_states as hidden_states_fn
    from confidence.backends.base import BackendConfig

    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    hidden_states_fn(dataset_id, backend_config, max_length=max_length, select_layer=select_layer, mode=mode, confidence_id=confidence_id, data_root_dir=data_root_dir)

@app.command("split")
def split(dataset_id: str, train_size: float = 0.8, seed: int = 42, data_root_dir: str = "data") -> None:
    from confidence.pipelines.split import split as split_fn

    split_fn(dataset_id, train_size=train_size, seed=seed, data_root_dir=data_root_dir)

@probe_app.command("train")
def train(confidence_id: str, dataset_ids: list[str], epochs: int = 500, data_root_dir: str = "data",
          model_id: str = None, cache_dir: str = None, compare_direct_llm: bool = True,
          max_comparison_samples: int = 100):
    from confidence.pipelines.train import train as train_fn

    train_fn(dataset_ids, confidence_id, epochs=epochs, data_root_dir=data_root_dir,
             model_id=model_id, cache_dir=cache_dir, compare_direct_llm=compare_direct_llm,
             max_comparison_samples=max_comparison_samples)
