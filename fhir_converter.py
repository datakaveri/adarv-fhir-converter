import os
import pandas as pd
import boto3
import json
import uuid
import copy
import re
import requests
from tqdm import tqdm
from botocore.exceptions import NoCredentialsError, ClientError
from dateutil import parser
from transformers import pipeline

# === Load HuggingFace sentiment model once ===
print("Loading sentiment analysis model...")
# Using a specific model version for reproducibility
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
print("Model loaded.")

# === Load Templates ===
# Assuming templates are in a 'templates' directory relative to the script
with open("./templates/Patient.json") as f:
    patient_template = json.load(f)
with open("./templates/Observation.json") as f:
    obs_template = json.load(f)
with open("./templates/Condition.json") as f:
    cond_template = json.load(f)
with open("./templates/Group.json") as f:
    grp_template = json.load(f)

# --- S3 Interaction Functions ---
def download_file_from_s3(s3_client, bucket, key, local_path):
    """Downloads a file from S3 to a local path inside the container."""
    try:
        print(f"Downloading s3://{bucket}/{key} to {local_path}...")
        s3_client.download_file(bucket, key, local_path)
        print("Download successful.")
        return True
    except ClientError as e:
        if e.response['Error']['Code'] == '404':
            print(f"Error: The object does not exist: s3://{bucket}/{key}")
        else:
            print(f"An S3 client error occurred: {e}")
        return False
    except Exception as e:
        print(f"An unexpected error occurred during download: {e}")
        return False

# === HELPERS ===
def is_datetime_column(unique_vals):
    """Checks if a series of values likely represents datetimes."""
    datetime_patterns = [
        re.compile(r"^\d{4}-\d{2}-\d{2}$"),
        re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"),
        re.compile(r"^\d{2}-\d{2}-\d{4}$"),
        re.compile(r"^\d{2}/\d{2}/\d{4}$"),
    ]
    cleaned_vals = [str(v).strip() for v in unique_vals if v and pd.notna(v)]
    if not cleaned_vals:
        return False
    # Check if all values match common datetime formats
    if all(any(p.match(v) for p in datetime_patterns) for v in cleaned_vals):
        return True
    # Fallback to broad parsing check
    try:
        for v in cleaned_vals:
            parser.parse(v)
        return True
    except (parser.ParserError, TypeError):
        return False

def infer_column_value_type(unique_vals):
    """Infers the data type of a column based on its unique values."""
    cleaned_vals = [str(v).strip().lower() for v in unique_vals if pd.notna(v) and str(v).strip()]
    if not cleaned_vals:
        return 'str' # Default to string if no data

    bool_vals = {"true", "false", "yes", "no", "1", "0"}
    if set(cleaned_vals).issubset(bool_vals) and len(set(cleaned_vals)) <= 2:
        return 'bool'
    
    if all(v.replace('.', '', 1).isdigit() for v in cleaned_vals):
        if any('.' in v for v in cleaned_vals):
            return 'float'
        return 'int'

    if is_datetime_column(unique_vals):
        return 'datetime'
        
    return 'str'

def infer_condition_status(value):
    """Uses a sentiment model to determine if a condition is 'confirmed' or 'refuted'."""
    if pd.isna(value) or str(value).strip() == "":
        return "confirmed" # Default assumption
    try:
        # Model returns 'POSITIVE' or 'NEGATIVE'
        result = classifier(str(value))[0]
        return "confirmed" if result["label"] == "POSITIVE" else "refuted"
    except Exception:
        # If model fails or value is un-analyzable, default to refuted
        return "refuted"

# === Resource Creators ===
def create_patient(pid):
    """Creates a FHIR Patient resource from a template."""
    patient = copy.deepcopy(patient_template)
    patient["id"] = pid
    patient["gender"] = "unknown" # Default gender
    return patient

def create_observation(obs_id, patient_id, display_text, codes, value, value_type):
    """Creates a FHIR Observation resource."""
    obs = copy.deepcopy(obs_template)
    obs["id"] = obs_id
    obs["status"] = "final"
    obs["subject"] = {"reference": f"Patient/{patient_id}"}
    obs["code"] = {
        "coding": [
            {"code": c["conceptid"], "display": c["conceptid_name"], "system": "http://snomed.info/sct"}
            for c in codes
        ],
        "text": display_text,
    }

    if pd.isna(value):
        obs["dataAbsentReason"] = {
            "coding": [{"system": "http://terminology.hl7.org/CodeSystem/data-absent-reason", "code": "unknown"}]
        }
    else:
        if value_type == 'bool':
            obs["valueBoolean"] = str(value).lower() in ["true", "yes", "1"]
        elif value_type == 'int':
            obs["valueInteger"] = int(value)
        elif value_type == 'float':
            obs["valueQuantity"] = {"value": float(value)}
        elif value_type == 'datetime':
            try:
                dt = parser.parse(str(value))
                obs["valueDateTime"] = dt.isoformat()
            except parser.ParserError:
                obs["valueString"] = str(value) # Fallback for unparsable dates
        else: # 'str'
            obs["valueString"] = str(value)
    return obs

def create_condition(cid, patient_id, display_text, codes, verification_status):
    """Creates a FHIR Condition resource."""
    cond = copy.deepcopy(cond_template)
    cond["id"] = cid
    cond["subject"] = {"reference": f"Patient/{patient_id}"}
    cond["code"] = {
        "coding": [
            {"code": c["conceptid"], "display": c["conceptid_name"], "system": "http://snomed.info/sct"}
            for c in codes
        ],
        "text": display_text,
    }
    cond["clinicalStatus"] = {
        "coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]
    }
    cond["verificationStatus"] = {
        "coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status", "code": verification_status}]
    }
    return cond

def create_group(gid, patient_ids):
    """Creates a FHIR Group resource to bundle all patients from the dataset."""
    grp = copy.deepcopy(grp_template)
    grp["id"] = gid
    grp["title"] = f"Cohort for dataset {gid}"
    grp["member"] = [{"entity": {"reference": f"Patient/{pid}"}} for pid in patient_ids]
    grp["quantity"] = len(patient_ids)
    return grp

def load_column_mapping(mapping_csv):
    """Loads and parses the column-to-snomed mapping file."""
    mapping_df = pd.read_csv(mapping_csv)
    column_metadata = {}
    for _, row in mapping_df.iterrows():
        search_term = str(row["search_term"]).strip()
        fhir_resource = str(row["fhir_resource"]).strip().lower()
        snomed_codes_raw = str(row["snomed_codes"]).split(",")
        
        concepts = []
        for code in snomed_codes_raw:
            match = re.match(r"^(.*)\((\d+)\)$", code.strip())
            if match:
                name, cid = match.groups()
                concepts.append({"conceptid": cid.strip(), "conceptid_name": name.strip()})
        
        column_metadata[search_term] = {
            "concepts": concepts,
            "fhir_resource": fhir_resource,
            "value_type": "condition" if fhir_resource == "condition" else None,
        }
    return column_metadata

# === MAIN CONVERTER ===
def convert_dataset_to_fhir(dataset_path, dataset_name, mapping_path, fhir_server_url):
    """Main function to process a dataset and upload it as FHIR resources."""
    print("Starting main conversion and upload process...")
    df = pd.read_excel(dataset_path) if dataset_path.endswith((".xlsx", ".xls")) else pd.read_csv(dataset_path)

    patient_ids = []
    column_metadata = load_column_mapping(mapping_path)
    
    headers = { "Content-Type": "application/fhir+json" }

    print("Inferring column value types...")
    for col in df.columns:
        if col in column_metadata and column_metadata[col]["fhir_resource"] != "condition":
            column_metadata[col]["value_type"] = infer_column_value_type(df[col].unique())

    print(f"Processing {len(df)} rows and uploading to FHIR server at {fhir_server_url}...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
        pid = str(uuid.uuid4())
        patient_ids.append(pid)
        
        resources_for_row = []
        patient_resource = create_patient(pid)
        resources_for_row.append(patient_resource)

        for col, val in row.items():
            if col not in column_metadata:
                continue

            info = column_metadata[col]
            if not info["concepts"]: # Skip if no SNOMED codes are mapped
                continue

            if info["fhir_resource"] == "patient.gender":
                # Update the patient resource directly
                gender_val = str(val).strip().lower()
                if gender_val in ["male", "female", "other", "unknown"]:
                     patient_resource["gender"] = gender_val
            elif info["fhir_resource"] == "observation":
                obs = create_observation(str(uuid.uuid4()), pid, col, info["concepts"], val, info["value_type"])
                resources_for_row.append(obs)
            elif info["fhir_resource"] == "condition":
                status = infer_condition_status(val)
                cond = create_condition(str(uuid.uuid4()), pid, col, info["concepts"], status)
                resources_for_row.append(cond)
        
        # Upload all resources for this row
        for resource in resources_for_row:
            url = f"{fhir_server_url}/{resource['resourceType']}/{resource['id']}"
            try:
                r = requests.put(url, headers=headers, data=json.dumps(resource), timeout=10)
                if r.status_code not in (200, 201):
                    tqdm.write(f"Error uploading {resource['resourceType']} {resource['id']}: {r.status_code} - {r.text}")
            except requests.exceptions.RequestException as e:
                tqdm.write(f"Network error uploading {resource['id']}: {e}")

    print("\nCreating and uploading final group resource...")
    group = create_group(dataset_name, patient_ids)
    url = f"{fhir_server_url}/Group/{group['id']}"
    try:
        r = requests.put(url, headers=headers, data=json.dumps(group), timeout=10)
        if r.status_code in (200, 201):
            print(f"Successfully uploaded Group '{group['id']}' with status {r.status_code}.")
        else:
            print(f"Error uploading Group {group['id']}: {r.status_code} - {r.text}")
    except requests.exceptions.RequestException as e:
        print(f"Network error uploading Group: {e}")

    print("Conversion and upload process finished.")

# === ARGO WORKFLOW ENTRYPOINT ===
def main():
    """Entrypoint for the Argo workflow."""
    print("--- Starting FHIR Converter Argo Workflow Step ---")

    # 1. Read mandatory configuration from environment variables
    s3_bucket = os.getenv('S3_BUCKET')
    s3_prefix_id = os.getenv('ID')
    dataset_name = os.getenv('ID') # Using ID as the dataset name for the Group resource
    aws_key = os.getenv('AWS_ACCESS_KEY_ID')
    aws_secret = os.getenv('AWS_SECRET_ACCESS_KEY')
    fhir_server_url = os.getenv('FHIR_SERVER_BASE_URL')

    if not all([s3_bucket, s3_prefix_id, dataset_name, aws_key, aws_secret, fhir_server_url]):
        print("FATAL: Missing one or more required environment variables.")
        print("Ensure S3_BUCKET, ID, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and FHIR_SERVER_BASE_URL are set.")
        exit(1)

    # 2. Initialize S3 client
    try:
        s3_client = boto3.client(
            's3',
            aws_access_key_id=aws_key,
            aws_secret_access_key=aws_secret
        )
    except NoCredentialsError:
        print("FATAL: AWS credentials not available to boto3.")
        exit(1)

    # 3. Discover dataset & mapping files in the S3 folder
    print(f"Searching for files in s3://{s3_bucket}/{s3_prefix_id}/ ...")
    dataset_key, mapping_key = None, None
    try:
        resp = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix=f"{s3_prefix_id}/")
        if "Contents" not in resp:
            print(f"FATAL: No files found in s3://{s3_bucket}/{s3_prefix_id}/")
            exit(1)

        for obj in resp["Contents"]:
            key = obj["Key"]
            if "combined_output" in key and (key.endswith((".xlsx", ".xls", ".csv"))):
                dataset_key = key
            if "fhir_mapping_upload" in key and key.endswith(".csv"):
                mapping_key = key

        if not dataset_key or not mapping_key:
            print("FATAL: Could not locate 'combined_output' dataset and/or 'fhir_mapping_upload' mapping file.")
            exit(1)
            
        print(f"Discovered dataset: {dataset_key}")
        print(f"Discovered mapping: {mapping_key}")

    except ClientError as e:
        print(f"FATAL: S3 Error while listing objects: {e}")
        exit(1)

    # 4. Download files to a temporary local path
    local_dataset_path = f"/tmp/{os.path.basename(dataset_key)}"
    local_mapping_path = "/tmp/mapping.csv"

    if not download_file_from_s3(s3_client, s3_bucket, dataset_key, local_dataset_path):
        exit(1)
    if not download_file_from_s3(s3_client, s3_bucket, mapping_key, local_mapping_path):
        exit(1)

    # 5. Execute the conversion and upload process
    convert_dataset_to_fhir(local_dataset_path, dataset_name, local_mapping_path, fhir_server_url)

    print("--- FHIR Converter Workflow Step Finished Successfully ---")

if __name__ == "__main__":
    main()