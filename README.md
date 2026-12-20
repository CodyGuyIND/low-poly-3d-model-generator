# Low-Poly 3D Model Generator

## ▶ Watch the tutorial



https://github.com/user-attachments/assets/e7c50234-0115-47d9-a8d7-6403844e58f2



Generate stylized low-poly 3D game asset packs procedurally in Python —
no Blender needed. Models are built from primitives with UVs, PBR
textures (base color / roughness / normal / AO), base-centre origin and
metre scale, exported as GLB (embedded textures) + OBJ, ready for
Unity / Unreal / Godot and for selling on Gumroad / Fab / itch.io.

## Usage

```bash
pip install numpy trimesh Pillow
python3 build_24packs.py     # 24 themed 5-model packs
python3 build_50pack.py     # one 50-model mega pack
```

Each pack folder gets `models/`, `textures/`, `preview/preview.jpg`,
`LISTING.md` and `LICENSE.txt`, zipped ready to upload.

Ready-made packs generated with this tool are sold on Gumroad
(search "low poly game props" by CodyGuyIND).

## Support

If this tool helps you, consider sponsoring the project on GitHub Sponsors.
Donations keep free tools like this maintained. ❤️

## License

MIT
