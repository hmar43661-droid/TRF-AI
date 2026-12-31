import urllib.request, traceback, torch
from spandrel import ModelLoader
from PIL import Image
url = "https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500.pth"
try:
    urllib.request.urlretrieve(url, "a.pth")
    d = ModelLoader().load_from_file("a.pth")
    out = d.model.eval()(torch.rand(1, 3, 64, 64))
    print("LOCAL OK", d.architecture.name, d.scale, tuple(out.shape), float(out.min()), float(out.max()))
except Exception:
    print("LOCAL FAIL"); traceback.print_exc()
Image.effect_noise((96, 64), 60).convert("RGB").save("t.png")
try:
    from gradio_client import Client, handle_file
    c = Client("Narvex/trf-ai-server")
    for settings in ['{"compare": true}', '{"model": "ani4k", "scale": 2}']:
        try:
            r = c.predict(handle_file("t.png"), settings, api_name="/process")
            print("SPACE OK", settings, str(r).split("/")[-1])
        except Exception as e:
            print("SPACE FAIL", settings, type(e).__name__, str(e)[:600])
except Exception:
    print("CONNECT FAIL"); traceback.print_exc()
