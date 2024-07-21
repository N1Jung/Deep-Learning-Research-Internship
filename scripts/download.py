from urllib.request import urlretrieve
from tqdm.autonotebook import tqdm
import os
from collections import namedtuple
from scripts.confiq import WEATHER_DATA_DIR, DATA_DIR, WEATHER_DATA_FILE_NAMES, BASE_MPI_URL
from functools import partial
import zipfile
from scripts.logger import create_logger


LOGGER = create_logger(__name__)


class DownloadProgressBar(tqdm):
    """
    Progress bar for tracking download progress
    
    Source
    ------
    https://stackoverflow.com/questions/15644964/python-progress-bar-and-downloads
    https://github.com/tqdm/tqdm#hooks-and-callbacks
    """
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def is_file_downloaded(name: str, search_dir: str = DATA_DIR) -> bool:
    """
    Checks if a file with the specified name exists in the given directory.

    Args
    ----
    name : str
        Name of the file to check.
    search_dir : str, optional
        Directory to search for the file. Default is DATA_DIR.

    Returns
    -------
    bool
        True if the file exists, False otherwise.
    """
    for _, _, files in os.walk(search_dir):
        if any([name.split('.')[0] in file for file in files]):
            return True
    return False


def download_data(url: str, dataset_name: str, file_name: str) -> bool:
    """
    Downloads dataset data from the specified URL and saves it in the specified folder with the specified name.
    
    Args
    ----
    url: str
        URL of the data to be downloaded.
    dataset_name: str
        Name of the folder, where the dataset will be saved.
    file_name: str
        Name of the file to save the data
    
    Returns
    -------
    bool
        True if the file was already downloaded, False otherwise. 
    """

    data_dir = os.path.join(DATA_DIR, dataset_name)

    if is_file_downloaded(file_name):
        LOGGER.info(f"File {file_name} already is downloaded")
        return True
    else:
        try:
            os.mkdir(data_dir)
        except FileExistsError:
            pass

    file_path = os.path.join(data_dir, file_name)

    with DownloadProgressBar(unit='B', unit_scale=True, unit_divisor=1024,
                             miniters=1, desc=url.split('/')[-1], ncols=1000) as t:
        urlretrieve(url=url, filename=file_path, reporthook=t.update_to)
        t.total = t.n
    
    return False


def download_weather_dataset():
    """
    Downloads the MPI weather dataset for timeseries prediction.
    """
    
    for file in tqdm(WEATHER_DATA_FILE_NAMES, unit=' Files downloaded', desc='Downloading'):
        url = os.path.join(BASE_MPI_URL, file)
        if download_data(url, WEATHER_DATA_DIR, file):
            continue
        with zipfile.ZipFile(file_path:=os.path.join(DATA_DIR, WEATHER_DATA_DIR, file)) as f:
            f.extractall(os.path.join(DATA_DIR, WEATHER_DATA_DIR))
        os.remove(file_path)
        