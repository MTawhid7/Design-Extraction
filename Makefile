# =============================================================================
# Makefile for the Image Splitter ML Project
# =============================================================================

# --- Configuration ---
# Use python3 explicitly for better cross-system compatibility.
PYTHON = python3

# Default directories. These can be overridden from the command line.
# Example: make run INPUT_DIR=my_images OUTPUT_DIR=my_results
INPUT_DIR ?= input_images
OUTPUT_DIR ?= output_results
DEBUG_DIR = $(OUTPUT_DIR)/debug
MODEL_PATH ?= models/best.pt
CONFIG_PATH ?= config.yaml
VENV_DIR = venv

# --- Phony Targets ---
# Declare targets that are not actual files. This is a best practice.
.PHONY: all install run clean clean-output help

# Default target to run if 'make' is called without arguments.
all: run

# --- Main Commands ---

install:
	@echo "-> Creating Python virtual environment in '$(VENV_DIR)'..."
	$(PYTHON) -m venv $(VENV_DIR)
	@echo "-> Activating environment and installing dependencies from requirements.txt..."
	@source $(VENV_DIR)/bin/activate; pip install -r requirements.txt
	@echo "✅ Installation complete. Activate the environment with: source $(VENV_DIR)/bin/activate"

run:
	@echo "-> Running the image splitter..."
	@source $(VENV_DIR)/bin/activate; $(PYTHON) main.py \
		--input-dir $(INPUT_DIR) \
		--output-dir $(OUTPUT_DIR) \
		--model $(MODEL_PATH) \
		--config $(CONFIG_PATH)
	@echo "✅ Processing complete. Results are in '$(OUTPUT_DIR)'."

# --- Cleanup Commands ---

clean-output:
	@echo "-> Clearing generated output files..."
	rm -rf $(OUTPUT_DIR)/*
	@echo "-> Output directory cleared."

clean:
	@echo "-> Performing a deep clean of the project..."
	@echo "  - Removing virtual environment..."
	rm -rf $(VENV_DIR)
	@echo "  - Removing Python cache files..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	@$(MAKE) clean-output
	@echo "✅ Project cleanup complete."

help:
	@echo "Available commands:"
	@echo "  make install      - Set up the virtual environment and install dependencies."
	@echo "  make run          - Process images in the default directories."
	@echo "  make clean-output - Remove all generated images from the output directory."
	@echo "  make clean        - Remove all generated files, including the virtual environment."
	@echo "  make help         - Show this help message."
	@echo ""
	@echo "You can override directories for the 'run' command:"
	@echo "  make run INPUT_DIR=path/to/my_inputs OUTPUT_DIR=path/to/my_outputs"