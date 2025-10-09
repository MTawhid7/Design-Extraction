# AI-Powered Image Splitter

This project is a robust Python application that uses a custom-trained YOLOv8 model to intelligently split a composite image into its four constituent panels. It has been architected to handle a wide variety of layouts and background styles, from clean grids to seamless, gradient backgrounds.

The core of the project is a two-stage pipeline:
1.  **AI-based Detection:** A YOLOv8 model, trained on a custom dataset with an advanced 4-channel (RGB + Edge) input, accurately detects the bounding boxes of the four panels, even in low-contrast scenarios.
2.  **Advanced Post-Processing:** A sophisticated pipeline then takes these panels and creates aesthetically pleasing final images by performing subject-aware centering and using Poisson Blending for seamless background integration.

## Features

-   **High-Accuracy Detection:** Powered by a custom-trained YOLOv8 model.
-   **Robust to Variations:** Handles different layouts, aspect ratios, and both uniform and gradient backgrounds.
-   **Seamless Compositing:** Uses Poisson Blending to eliminate seams and background color mismatches.
-   **Subject-Aware Centering:** Intelligently centers the final output based on the subject (e.g., logo), not just the garment.
-   **Professional Workflow:** Managed with a `Makefile` for easy installation and execution.
-   **Configurable:** All key parameters are exposed in a `config.yaml` file for easy tuning.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd image-splitter-ml
    ```

2.  **Download the Model:**
    Place your trained `best.pt` file into a `models/` directory in the project root.

3.  **Create the environment and install dependencies:**
    This project uses a `Makefile` for convenience.
    ```bash
    make install
    ```
    This will create a `venv` folder and install all required packages.

## How to Run

1.  **Activate the virtual environment:**
    ```bash
    source venv/bin/activate
    ```

2.  **Place input images:**
    Add the composite images you want to process into the `input_images/` directory.

3.  **Run the application:**
    ```bash
    make run
    ```

4.  **Check the output:**
    The final, split images will be saved in the `output_results/` directory.

You can also specify different directories from the command line:
```bash
make run INPUT_DIR=path/to/my_inputs OUTPUT_DIR=path/to/my_outputs