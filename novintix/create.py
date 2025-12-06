import os

def create_project_structure(project_name="novintix_cnn_project"):
    """
    Creates the necessary directory structure for the CNN classification project.
    
    Args:
        project_name (str): The name of the main project directory.
    """
    
    # 1. Define the core directories and files
    directories = [
        # Main Folders
        project_name,
        os.path.join(project_name, "src"),
        os.path.join(project_name, "data"),
        os.path.join(project_name, "models"), # For saving the trained model
        
        # Data Subfolders (for flow_from_directory)
        os.path.join(project_name, "data", "train", "cats"),
        os.path.join(project_name, "data", "train", "dogs"),
        os.path.join(project_name, "data", "validation", "cats"),
        os.path.join(project_name, "data", "validation", "dogs"),
    ]
    
    # Core files to be created (empty or with basic content)
    files_to_create = [
        os.path.join(project_name, "main.py"),
        os.path.join(project_name, "requirements.txt"),
        os.path.join(project_name, "README.md"),
        os.path.join(project_name, "src", "__init__.py"), # Makes src a package
        os.path.join(project_name, "src", "model_builder.py"),
        os.path.join(project_name, "src", "visualizations.py"),
    ]
    
    # 2. Create Directories
    print(f"Creating project directory: {project_name}/")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        
    # 3. Create Files
    print("Creating core files...")
    for file_path in files_to_create:
        # Create an empty file
        with open(file_path, 'w') as f:
            if file_path.endswith('requirements.txt'):
                f.write('tensorflow\nnumpy\nscikit-learn\nmatplotlib\nseaborn\n')
            elif file_path.endswith('__init__.py'):
                f.write('') # Leave empty
            else:
                f.write("# Project file created by structure script\n")
    
    print("\n✅ Structure created successfully!")
    print(f"Next steps: 1. Place your images in the 'data/' folders. 2. Fill in the code in the 'src/' files.")

if __name__ == "__main__":
    create_project_structure()
    