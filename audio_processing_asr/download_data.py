import urllib.request
import zipfile
import os

url = 'https://zenodo.org/api/records/1219621/files/CaFE_48k.zip/content'
zip_path = 'c:/c_projects/makeyourownneuralnetwork/hw10_solution/data/CaFE_48k.zip'
extract_dir = 'c:/c_projects/makeyourownneuralnetwork/hw10_solution/data'

print('Downloading CaFE dataset (48kHz)...')
urllib.request.urlretrieve(url, zip_path)
print('Download complete. Extracting...')

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print('Extraction complete. Done!')
