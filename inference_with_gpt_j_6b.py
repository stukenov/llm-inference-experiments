
import torch
from transformers import GPTJForCausalLM, AutoTokenizer
import ipywidgets as widgets
from IPython.display import display
import threading

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GPTJForCausalLM.from_pretrained("EleutherAI/gpt-j-6B", revision="float16", low_cpu_mem_usage=True)
model.to(device)
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")

# Create a text input widget for the prompt
prompt_input = widgets.Textarea(
    description='Prompt:',
    style={'description_width': 'initial'}
)

# Create an output widget to display the generated text
output = widgets.Output()

# Create a label to show the status of the generation process
status_label = widgets.Label(value="")

def generate_and_show(prompt):
    status_label.value = "Generating text, please wait..."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    generated_ids = model.generate(input_ids, do_sample=True, temperature=0.9, max_length=200)
    generated_text = tokenizer.decode(generated_ids[0])
    with output:
        output.clear_output()
        print(generated_text)
    status_label.value = ""  # Clear the status label once text is generated

# Create a button to generate text
generate_button = widgets.Button(
    description='Generate',
    button_style='success',
    tooltip='Click to generate text'
)

# Event handler for the generate button
def on_generate_button_clicked(b):
    threading.Thread(target=generate_and_show, args=(prompt_input.value.strip(),)).start()

generate_button.on_click(on_generate_button_clicked)

# Display the widgets and the status label
display(prompt_input, generate_button, status_label, output)

