#
This repo is based on [PyMARL](https://github.com/oxwhirl/pymarl). For building python enivroments and more information, please refer to PyMARL.

# Training
## Train with ppo
```bash
python src/main.py --config=ppo --env-config=sc2 with env_args.map_name=2s3z
```

## Train with factorized coma
```bash
python src/main.py --config=fac_coma --env-config=sc2 with env_args.map_name=2s3z
```

# Experiments 
ppo loss
![loss plot](./images_plot/train_loss.svg)