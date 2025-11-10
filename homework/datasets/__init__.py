from . import classification_dataset, road_dataset

def load_dataset(dataset_name: str, dataset_path: str, **kwargs):
    if dataset_name == "classification":
        return classification_dataset.load_data(dataset_path, **kwargs)
    elif dataset_name == "drive":
        return road_dataset.load_data(dataset_path, **kwargs)
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")
