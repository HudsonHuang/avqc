import sys, json, os, time
import numpy as np, soundfile as sf, torch
from stable_audio_tools.models.autoencoders import create_autoencoder_from_config
from safetensors.torch import load_file
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg=json.load(open(os.path.join(ROOT,"models/sao/model_config.json")))
pt=cfg["model"]["pretransform"]
ae_cfg={"model": pt["config"], "sample_rate": cfg["sample_rate"]}
ae=create_autoencoder_from_config(ae_cfg)
sd=load_file(os.path.join(ROOT,"models/sao/model.safetensors"))
sub={k[len("pretransform.model."):]:v for k,v in sd.items() if k.startswith("pretransform.model.")}
missing, unexpected = ae.load_state_dict(sub, strict=False)
print("loaded", len(sub), "missing", len(missing), "unexpected", len(unexpected))
print("missing sample", missing[:3], "unexpected sample", unexpected[:3])
ae.eval()
trk=json.load(open(os.path.join(ROOT,"data/musdb10/tracks.json")))[0]
a,sr=sf.read(os.path.join(ROOT,"data/musdb10",trk,"mixture.wav"), always_2d=True)
seg=a[:10*sr].T.astype(np.float32)
x=torch.from_numpy(seg)[None]
print("input", tuple(x.shape), sr)
t0=time.time()
with torch.no_grad():
    z=ae.encode(x); y=ae.decode(z)
print("latent", tuple(z.shape), "time %.1fs"%(time.time()-t0), "out", tuple(y.shape))
rec=y[0].numpy().T
os.makedirs(os.path.join(ROOT,"data/recon_sao"), exist_ok=True)
sf.write(os.path.join(ROOT,"data/recon_sao/ref.wav"), seg.T, sr)
sf.write(os.path.join(ROOT,"data/recon_sao/rec.wav"), rec, sr)
print("saved")
