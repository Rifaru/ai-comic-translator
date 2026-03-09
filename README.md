# ai-comic-translator
Local AI-powered comic/manga translator using Intel OpenVINO (OCR on iGPU) + NVIDIA GPU (translation). No API limits, works offline.

# Screen OCR Translator

A convenient tool for translating text directly from your computer screen. It allows you to select any area on the screen, recognizes the text using local Vision models (via OpenVINO), and translates it from English to Russian using a local LLM server (e.g., KoboldCPP). 

Perfect for translating visual novels, comics, manga, and games that lack built-in localization.

> ⚠️ **IMPORTANT NOTE FROM THE AUTHOR**
> This project was created, configured, and optimized **exclusively for my specific hardware (Intel Iris Xe integrated graphics + 3050ti)** and is strictly hardcoded for **translating into Russian** (specific instructions for translating names, slang, and preserving context are baked in).
> 
> **If you need to modify this program for your own needs (a different language, an NVIDIA/AMD graphics card, or a different inference engine):**
> You don't need to be a programmer! Simply copy the text from all the project files (`.py` files) and paste them into any smart AI (ChatGPT, Claude, Gemini, etc.) along with this prompt: 
> *"Here is the code for a program. Please adapt it for my target language [your language] and my hardware[your graphics card, e.g., NVIDIA RTX 3060, use CUDA instead of OpenVINO]."*.

---

##  System Requirements

* **OS:** Windows 10 / 11
* **Python:** Version **3.10 — 3.12** is highly recommended (newer versions may have compatibility issues with OpenVINO).
* **Hardware (OCR):** By default, this is configured to use Intel processors or integrated graphics (CPU or iGPU).
* **Third-Party Software:** A running local **KoboldCPP** server (or an OpenAI API compatible alternative) running on port `5001`. The loaded LLM should be capable of high-quality translation.

**Main libraries used (installed automatically):**
* `PySide6` — GUI framework.
* `mss` + `opencv-python` + `Pillow` — Screen capturing and image processing.
* `openvino`, `optimum-intel`, `transformers` — Loading and converting OCR models.
* `keyboard` — Global hotkeys setup.

---

##  How to Install

1. **Download the project** (clone the repository or download the ZIP archive and extract it to a convenient folder).
2. Ensure you have Python installed (make sure to check the *"Add Python to PATH"* box during installation).
3. Open the project folder, find the `start.bat` file, and run it.
   * The script will automatically create a virtual environment (`venv`).
   * It will download and install all necessary dependencies from `requirements.txt`.
   * *Note: The first launch might take a few minutes as it downloads large machine learning libraries.*

*(If you prefer manual installation: run `python -m venv venv`, then `venv\Scripts\activate`, and finally `pip install -r requirements.txt`).*

---

##  How to Run and Use

### Step 1. Preparing the Translator
The program sends recognized text to a local text-based neural network.
1. Download and launch [KoboldCPP](https://github.com/LostRuins/koboldcpp).
2. Load any LLM model into it (preferably one fine-tuned for translation or following instructions).
3. Make sure the server is running on port `5001` (this is the default port set in `config.py`).

### Step 2. Launching the Program
1. Run the `start.bat` file.
2. On the first launch, the **Settings Window (Launcher)** will open:
   * In the "Download" (Скачать) section, enter a HuggingFace model ID (Recommended: `HuggingFaceTB/SmolVLM-500M-Instruct`) and click **Download**. 
   * The program will automatically download and convert it to the OpenVINO format for fast inference.
   * Select your compute device (GPU for integrated graphics, CPU, or AUTO).
3. Click the **"▶ Start Translator" (Запустить переводчик)** button. The program will minimize and run in the background.

### Step 3. Usage (Hotkeys)

While the program is running in the background, use the following shortcuts:

* <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>Q</kbd> — **Translate an area.** The screen will dim, and your cursor will turn into a crosshair. Select the area containing the text. The program will recognize it and display a pop-up window with the translation right next to the selected area.
* <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>M</kbd> — **Settings.** Open the settings menu to change the model, prompt, or image preprocessing parameters (Upscale, Sharpen).
* <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>X</kbd> — **Quit.** Completely close the program.

> ** Tip:** To close a pop-up window with a finished translation, simply left-click anywhere on it.

---

##  Screenshots



---<img width="1407" height="697" alt="Screenshot 2026-03-09 083940" src="https://github.com/user-attachments/assets/b805ea78-728a-4ad5-9dba-1cfe070a5f42" />
<img width="1410" height="907" alt="Screenshot 2026-03-09 083726" src="https://github.com/user-attachments/assets/3e4ddbe6-d62f-483a-b815-c7594fa22134" />
<img width="730" height="769" alt="Screenshot 2026-03-09 083534" src="https://github.com/user-attachments/assets/4ee3e58d-ffbc-4311-80fb-388e528f6d80" />
<img width="1057" height="973" alt="Screenshot 2026-03-09 083438" src="https://github.com/user-attachments/assets/23a8d751-b4f7-44a7-a104-a74f48b7d520" />


##  Advanced Settings (config.py)
If you want to tweak the program's behavior without touching the AI logic, open the `config.py` file in any text editor. There you can change:
* Global hotkeys (`HOTKEY_TRANSLATE`, etc.).
* The URL for the KoboldCPP API (`KOBOLD_URL`).
* The System Prompt (`SYSTEM_PROMPT`), which dictates the translation style (handling names, unit conversions, and sound effects).
