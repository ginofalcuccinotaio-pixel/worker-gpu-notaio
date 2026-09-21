import os
from google.cloud import storage
from typing import Optional

_storage_client: Optional[storage.Client] = None

def get_storage_client() -> storage.Client:
    """Retorna un cliente singleton de Google Cloud Storage."""
    global _storage_client
    if _storage_client is None:
        _storage_client = storage.Client()
    return _storage_client

def download_blob(bucket_name: str, source_blob_name: str, destination_file_name: str):
    """
    Descarga un archivo desde Google Cloud Storage con validación anti-zombies.
    """
    print(f"⬇️ Descargando de GCS: gs://{bucket_name}/{source_blob_name} -> {destination_file_name}")
    client = get_storage_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    
    # Crear directorio padre si no existe
    os.makedirs(os.path.dirname(destination_file_name), exist_ok=True)
    blob.download_to_filename(destination_file_name)
    
    # Validación anti-archivos vacíos
    file_size = os.path.getsize(destination_file_name)
    if file_size == 0:
        raise ValueError(f"El archivo descargado está vacío: {source_blob_name}")
    print(f"✅ Descarga completada: {file_size} bytes")

def upload_blob(bucket_name: str, source_file_name: str, destination_blob_name: str):
    """
    Sube un archivo local a Google Cloud Storage.
    """
    print(f"⬆️ Subiendo a GCS: {source_file_name} -> gs://{bucket_name}/{destination_blob_name}")
    if not os.path.exists(source_file_name):
        raise FileNotFoundError(f"Archivo a subir no existe: {source_file_name}")
        
    client = get_storage_client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(source_file_name)
    print(f"✅ Archivo subido con éxito: gs://{bucket_name}/{destination_blob_name}")
