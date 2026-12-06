import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from datetime import datetime
from pathlib import Path

meta = FileMetaDataset()
meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
meta.MediaStorageSOPInstanceUID = generate_uid()
meta.TransferSyntaxUID = ExplicitVRLittleEndian
meta.ImplementationClassUID = generate_uid()

ds = FileDataset("synthetic_mri.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
ds.SOPClassUID = meta.MediaStorageSOPClassUID
ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
ds.Modality = "MR"
ds.PatientName = ""
ds.PatientID = ""
ds.Rows = 128
ds.Columns = 128
ds.SamplesPerPixel = 1
ds.PhotometricInterpretation = "MONOCHROME2"
ds.BitsAllocated = 16
ds.BitsStored = 16
ds.HighBit = 15
ds.PixelRepresentation = 0
ds.ContentDate = datetime.now().strftime("%Y%m%d")
ds.ContentTime = datetime.now().strftime("%H%M%S")
ds.PixelData = np.random.randint(0, 4096, (128,128), dtype=np.uint16).tobytes()
ds.save_as("synthetic_mri.dcm", enforce_file_format=True)

print("Created:", Path("synthetic_mri.dcm").resolve())
