import json

nb_path = r'C:\Users\Kavya\OneDrive\Desktop\number_plate\indian_number_plate_recognition.ipynb'
with open(nb_path, 'r') as f:
    nb = json.load(f)

cell = nb['cells'][39]
print(f'Cell 40 type: {cell["cell_type"]}')
if cell['cell_type'] == 'markdown':
    print('Source:', cell['source'])
elif cell['cell_type'] == 'code':
    print('First lines:', cell['source'][:3])