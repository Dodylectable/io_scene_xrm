# io_scene_xrm
A Blender 4.X+ plugin to import and export models, skeletons, animations and levels for the Legacy of Kain and Tomb Raider Remasters *(Including support for the originals)*.
***(THIS PLUGIN WAS TESTED WITH STEAM VERSIONS OF THE GAMES, OTHER VERSIONS ARE UNTESTED!)***

The [wiki](https://github.com/Dodylectable/io_scene_xrm/wiki) has everything you need to know to get started on modding these games or knowing how they work.

# Features
- **Global**: Functions and parsers are well-documented and print information in the System Console. *(In case you're curious or troubleshooting)*
- **Global**: Batch importing and a Blender Orientation + Scale option that stands models up and scales them to metres. *(Exporting from under it writes the game's coordinates back)*
- **Models**: An import option to import the game's original normals or to recalculate them. *(Looks smoother)*
- **Models**: An import option to import the model's textures which also sets up the shaders in each material node used by the model.
- **Models**: The game's material data is kept per material node in **Material Properties > XRM Material**. *(Texture names, blend modes, shader values and render flags)*
- **Models**: The ability to assign random colors to materials or not. *(To help with distinguishing submeshes)*
- **Skeletons and Animations**: Supported for every game with an optional **Root Motion** option, Tomb Raider models get the skeleton of the object they replace and Lara's outfit, head and hair are assembled on one skeleton.
- **Levels**: Tomb Raider I-V, Angel of Darkness and the original Legacy of Kain areas including the remasters' HD geometry and the games' shading.

| Game                                    | File Type                                      | Importable? | Exportable? |
| --------------------------------------- | ---------------------------------------------- | ----------- | ----------- |
| Tomb Raider I-V                         | .TRM (Models) / .TRL (Lip Sync)                | Yes         | .TRM Only   |
| Tomb Raider I-V                         | .PHD / .TR2 / .TR4 / .TRC (Levels, Animations) | Yes         | No          |
| Angel of Darkness                       | .CHR (Models) / .TMT (Morph Targets)           | Yes         | Yes         |
| Angel of Darkness                       | .CAL (Animations) / .GMX (Levels)              | Yes         | No          |
| Angel of Darkness Remastered            | .MSH (Static Models)                           | Yes         | Yes         |
| Soul Reaver I-II / Defiance             | .SRM                                           | Yes         | Yes         |
| Soul Reaver I-II / Defiance (Originals) | .PCM / .(X64.)DRM                              | Yes         | No          |

# Credits
- Aspyr, Saber Interactive, PlayEveryWare and all developers that worked on these awesome remasters
- MuruCoder for initial research of the TRM format
- Nakamichi680 for the Angel of Darkness research
- Neptuwunium for some help with Defiance Remastered's shaders
