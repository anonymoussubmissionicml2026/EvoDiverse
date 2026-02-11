# EvoDiverse

## Setups
You need to get an Azure API key for Deepseek V3.2.

### Package Installation
```bash
conda create -n EvoDiverse python=3.9
conda activate EvoDiverse
conda install pytorch
pip install PyTDC 
pip install PyYAML
pip install rdkit
pip install transformers
pip install sentencepiece
pip install selfies
```

Then we can activate conda via following command. 
```bash
conda activate EvoDiverse 
```


### Experiments
The experiments are conducted on `jnk3` and `gsk3b`oracle tasks.


```bash
# jnk3 task
python run.py --method ptleo --oracles jnk3 --config_default hparams_default.yaml --max_oracle_calls 10000 --seed 0 1 2
# gsk3b task
python run.py --method ptleo --oracles gsk3b --config_default hparams_default.yaml --max_oracle_calls 10000 --seed 0 1 2
```