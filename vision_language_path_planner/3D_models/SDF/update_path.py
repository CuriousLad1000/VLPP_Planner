import os
from pathlib import Path

def update_sdf_files():
    # Define the directory containing your SDF files
    target_dir = Path("/home/ubuntu/vision_language_path_planner/3D_models/SDF/")
    
    # Define the exact strings to search for and replace
    old_string = "file:///home/ubuntu/vision_language_path_planner/code/3D_models/"
    new_string = "file:///home/ubuntu/vision_language_path_planner/3D_models/"
    
    # Counter for tracking changes
    modified_count = 0
    
    # Verify directory exists before starting
    if not target_dir.exists():
        print(f"Error: The directory {target_dir} does not exist.")
        return

    # Loop through all items in the directory
    for file_path in target_dir.iterdir():
        # Only process files ending with .sdf
        if file_path.is_file() and file_path.suffix.lower() == '.sdf':
            try:
                # Read the current contents of the file
                content = file_path.read_text(encoding='utf-8')
                
                # Check if the old path exists in this file
                if old_string in content:
                    # Replace all occurrences
                    updated_content = content.replace(old_string, new_string)
                    
                    # Write the updated content back to the same file
                    file_path.write_text(updated_content, encoding='utf-8')
                    print(f"Updated paths in: {file_path.name}")
                    modified_count += 1
                    
            except Exception as e:
                print(f"Failed to process {file_path.name}: {e}")

    print(f"\nTask finished. Successfully updated {modified_count} SDF files.")

if __name__ == "__main__":
    update_sdf_files()

