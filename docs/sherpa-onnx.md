# Installation
I installed through yay using command 

```
yay -S sherpa-onnx-bin
```
 After that ,install sherpa-onnx-cli helper tool with this:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install click sentencepiece pypinyin
pip3 install sherpa-onnx
# verify installation
sherpa-onnx-cli text2token --help
```

# Testing keyword detection with our wav file
Before testing ensure our wav file is mono

This [link](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html) guides you to install kws model

After installing that you can encode your custom keywords using the following command:

```bash
sherpa-onnx-cli text2token     --tokens=kws_model/tokens.txt     --tokens-type=phone+ppinyin     --lexicon=kws_model/en.phone     test_wavs/keywords_raw.txt test_wavs/keywords.txt
```

Change this command based on the model and wav files you have


Command for running the actual keyword detection:


sherpa-onnx-keyword-spotter   --encoder=encoder-epoch-12-avg-2-chunk-16-left-64.onnx   --decoder=decoder-epoch-12-avg-2-chunk-16-left-64.onnx   --joiner=joiner-epoch-12-avg-2-chunk-16-left-64.onnx   --tokens=tokens.txt   --keywords-file=keywords.txt   test_wavs/01_no_alexa.wav   test_wavs/02_single_alexa.wav   test_wavs/03_multiple_alexa.wav

