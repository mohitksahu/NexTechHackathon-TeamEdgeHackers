import pandas as pd
import sys
import os

def export_attack_data(dataset_path, attack_type, output_path):
    # Load the dataset
    df = pd.read_csv(dataset_path)
    # Normalize attack type for matching
    attack_type = attack_type.lower()
    # Filter rows where label matches attack type (case-insensitive)
    filtered = df[df['label'].str.lower().str.contains(attack_type)]
    # Save filtered data to CSV
    filtered.to_csv(output_path, index=False)
    print(f"Exported {len(filtered)} rows for attack '{attack_type}' to {output_path}")

if __name__ == "__main__":
    # Usage: python attack_data_exporter.py <attack_type>
    if len(sys.argv) < 2:
        print("Usage: python attack_data_exporter.py <attack_type>")
        sys.exit(1)
    attack_type = sys.argv[1]
    dataset_path = os.path.join(os.path.dirname(__file__), "data")
    output_path = os.path.join(os.path.dirname(__file__), f"{attack_type}_attack_data.csv")
    export_attack_data(dataset_path, attack_type, output_path)
