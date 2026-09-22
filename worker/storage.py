import os
from google.cloud import storage

_storage_client = None

def get_storage_client():
    """Retorna un cliente singleton de Google Cloud Storage."""
    global _storage_client
    if _storage_client is None:
        _storage_client = storage.Client()
    return _storage_client

def download_blob(bucket_name: str, source_blob_name: str, destination_file_name: str):
    """Descarga un blob de Google Cloud Storage al disco local."""
    client = get_storage_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    os.makedirs(os.path.dirname(destination_file_name), exist_ok=True)
    blob.download_to_filename(destination_file_name)

def upload_blob(bucket_name: str, source_file_name: str, destination_blob_name: str):
    """Sube un archivo local a Google Cloud Storage."""
    client = get_storage_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(source_file_name)
