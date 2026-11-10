import os


def segmentation_output_exists(save_folder, file_name):
    image_name = file_name.split(".")[0]
    return os.path.isfile(os.path.join(save_folder, "SAM", image_name + ".npy"))
