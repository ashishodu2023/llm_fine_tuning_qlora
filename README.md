
# LLM Fine-Tuning with QLoRA

This project provides a set of scripts for fine-tuning Large Language Models (LLMs) using the QLoRA (Quantization and Low-Rank Adapters) method.

## Getting Started

These instructions will get you a copy of the project up and running on your local machine for development and testing purposes.

### Prerequisites

* Python 3.8+
* NVIDIA GPU with CUDA support

### Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd LLMFineTuning
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Prepare your data:**
   - Create a `data.jsonl` file in the root directory. Each line should be a JSON object representing a training example, with a "text" field containing the training string. For example:
     ```json
     {"text": "Your training text here."}
     {"text": "Another training example."}
     ```

2. **Run the fine-tuning script:**
   ```bash
   python qlora_sft.py
   ```
   This will train the model and save the adapter weights in the `output/qlora_out` directory.

3. **Merge the adapter weights:**
   ```bash
   python merge_adapters.py
   ```
   This will merge the adapter weights with the base model and save the full model in the `output/merged_model` directory.

4. **Run inference:**
   - To run inference with the merged model:
     ```bash
     python infer_qlora_merged_models.py
     ```
   - To run inference directly with the adapters (without merging):
     ```bash
     python infer_qlora_adapters.py
     ```

## File Descriptions

- `qlora_sft.py`: The main script for supervised fine-tuning (SFT) of the LLM using QLoRA.
- `merge_adapters.py`: Merges the trained LoRA adapters with the base model to create a standalone fine-tuned model.
- `infer_qlora_adapters.py`: Runs inference on a model using the base model and the trained LoRA adapters.
- `infer_qlora_merged_models.py`: Runs inference on the merged, fine-tuned model.
- `data.jsonl`: The training data file (you need to create this).
- `requirements.txt`: A list of the Python dependencies for the project.
- `output/`: The directory where the trained models and adapters are saved.

## Dependencies

The main libraries used in this project are:

- `torch`
- `transformers`
- `datasets`
- `huggingface-hub`
- `accelerate`
- `bitsandbytes`
- `sentencepiece`
- `protobuf`
- `safetensors`
- `ninja`
- `packaging`
