import glob
import os
import re

import numpy as np


def get_filename_list(dir_path, pattern="*", ext="*"):
    filename_list = []
    for root, _, _ in os.walk(dir_path):
        file_path_pattern = os.path.join(root, f"{pattern}.{ext}")
        files = sorted(glob.glob(file_path_pattern))
        filename_list += files
    return filename_list


def get_meta_list(file_list):
    label_list = []
    source_list = []
    for file in file_list:
        label_list.append(1 if "_anomaly_" in file else 0)
        source_list.append("source" if "_source_" in file else "target")
    return label_list, source_list


def get_data_list(file_dirs):
    file_list = []
    for fd in file_dirs:
        files = get_filename_list(fd, ext="wav")
        file_list.extend(files)
    label_list, source_list = get_meta_list(file_list)
    return file_list, label_list, source_list


def get_attributes(file_list, source_list):
    machine_list = []
    attrs = []
    for idx, ext_id in enumerate(file_list):
        source = str(source_list[idx])
        machine = ext_id.split("/")[-3]
        file = ext_id.split("/")[-1]
        section_id = re.findall("section_[0-9][0-9]", file)[0].split("_")[-1]
        att_id = "_".join(file.split(".wav")[0].split("_")[6:])
        machine_id = machine + "_" + section_id
        machine_list.append(machine)
        attrs.append("###".join([machine_id, att_id, source]))
    return np.array(machine_list), np.array(attrs)


def prepare_data(split_dirs):
    file_list, label_list, source_list = get_data_list(split_dirs)
    machine_names, file_attrs = get_attributes(file_list, source_list)
    return file_list, label_list, source_list, machine_names, file_attrs


def get_dcase2026(train_split="train"):
    import yaml

    with open("./data_config.yaml", "r") as ymlfile:
        data_config = yaml.load(ymlfile, Loader=yaml.FullLoader)

    if train_split in ["train", "add", "train+add"]:
        train_dirs = sorted(data_config["dcase2026_train_dirs"])
    else:
        raise ValueError(f"Unsupported DCASE2026 train_split: {train_split}")

    test_dirs = sorted(data_config["dcase2026_test_dirs"])
    train_file_list, train_label_list, train_source_list, train_machine_names, train_file_attrs = prepare_data(train_dirs)
    test_file_list, test_label_list, test_source_list, test_machine_names, test_file_attrs = prepare_data(test_dirs)

    datasets = {
        "train": {
            "file_list": train_file_list,
            "label_list": train_label_list,
            "source_list": train_source_list,
            "machine_names": train_machine_names,
            "file_attrs": train_file_attrs,
        },
        "test": {
            "file_list": test_file_list,
            "label_list": test_label_list,
            "source_list": test_source_list,
            "machine_names": test_machine_names,
            "file_attrs": test_file_attrs,
        },
        "valid": {
            "file_list": test_file_list,
            "label_list": test_label_list,
            "source_list": test_source_list,
            "machine_names": test_machine_names,
            "file_attrs": test_file_attrs,
        },
    }
    return datasets
