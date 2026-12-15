#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p data .cache/encoder/1_Pooling
if [ ! -f data/uci.zip ]; then
  curl -fsSL https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip -o data/uci.zip
fi
for file in modules.json config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt 1_Pooling/config.json config_sentence_transformers.json sentence_bert_config.json model.safetensors; do
  dest=".cache/encoder/$file"
  if [ ! -s "$dest" ]; then
    curl --retry 2 -fsSL "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$file" -o "$dest.part"
    mv "$dest.part" "$dest"
  fi
done
