"""Export to Tiled (https://www.mapeditor.org): a .tsx tileset and a .tmx map.

The tileset carries a "plateau top" terrain set (Tiled's "mixed" wang set, corners and sides),
so the plateau can also be painted by hand in Tiled, and a few properties per tile:
  kind      ground | top | cliff | stairs | shadow | decor
  walkable  false for cliffs and obstacle decoration (bushes, rocks)
From Tiled the map goes into most engines: Godot (YATI or Tiled importer plugins), Unity
(SuperTiled2Unity), Defold, GameMaker, Phaser, and others.
"""

from xml.sax.saxutils import escape

import numpy as np

from .layouts import BLOB_MASKS, E, N, NE, NW, S, SE, SW, W
from .decor import DECOR_BLOCKING, DECOR_NAMES
from .tiles34 import CLIFF_FIRST, DECOR_FIRST, SHADOW_FIRST, STAIR_FIRST, TILE_COUNT, TOP_FIRST

TILED_VERSION = "1.10"


def _kind(i: int) -> str:
    if i == 0:
        return "ground"
    if i < CLIFF_FIRST:
        return "top"
    if i < STAIR_FIRST:
        return "cliff"
    if i < DECOR_FIRST:
        return "stairs"
    if i < SHADOW_FIRST:
        return "decor"
    return "shadow"


def _wangid(mask: int) -> str:
    # Tiled order: top, top-right, right, bottom-right, bottom, bottom-left, left, top-left
    bits = [N, NE, E, SE, S, SW, W, NW]
    return ",".join("1" if mask & b else "0" for b in bits)


def tsx(name: str, image: str, image_size: tuple, T: int, columns: int, color: str = "#5ca846",
        tilecount: int = TILE_COUNT) -> str:
    w, h = image_size
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<tileset version="{TILED_VERSION}" name="{escape(name)}" tilewidth="{T}" tileheight="{T}" '
        f'tilecount="{tilecount}" columns="{columns}">',
        f' <image source="{escape(image)}" width="{w}" height="{h}"/>',
    ]
    for i in range(tilecount):
        kind = _kind(i)
        blocking = kind == "cliff" or (kind == "decor" and DECOR_BLOCKING[i - DECOR_FIRST])
        walk = "false" if blocking else "true"
        props = [f'   <property name="kind" value="{kind}"/>',
                 f'   <property name="walkable" type="bool" value="{walk}"/>']
        if kind == "decor":
            props.append(f'   <property name="name" value="{DECOR_NAMES[i - DECOR_FIRST]}"/>')
        lines += [f' <tile id="{i}">', '  <properties>'] + props + ['  </properties>', ' </tile>']
    full = TOP_FIRST + BLOB_MASKS.index(255)
    lines += [' <wangsets>',
              f'  <wangset name="plateau top" type="mixed" tile="{full}">',
              f'   <wangcolor name="top" color="{color}" tile="{full}" probability="1"/>']
    for i, m in enumerate(BLOB_MASKS):
        lines.append(f'   <wangtile tileid="{TOP_FIRST + i}" wangid="{_wangid(m)}"/>')
    lines += ['  </wangset>', ' </wangsets>', '</tileset>', '']
    return "\n".join(lines)


def tmx(layers: list, T: int, tileset_file: str, properties: dict | None = None) -> str:
    rows, cols = layers[0][1].shape
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<map version="{TILED_VERSION}" orientation="orthogonal" renderorder="right-down" '
        f'width="{cols}" height="{rows}" tilewidth="{T}" tileheight="{T}" infinite="0" '
        f'nextlayerid="{len(layers) + 1}" nextobjectid="1">',
    ]
    if properties:
        lines.append(' <properties>')
        for k, v in properties.items():
            lines.append(f'  <property name="{escape(str(k))}" value="{escape(str(v))}"/>')
        lines.append(' </properties>')
    lines.append(f' <tileset firstgid="1" source="{escape(tileset_file)}"/>')
    for n, (name, ids) in enumerate(layers, 1):
        gids = np.where(ids >= 0, ids + 1, 0)
        csv = ",\n".join(",".join(str(int(v)) for v in row) for row in gids)
        lines += [f' <layer id="{n}" name="{escape(name)}" width="{cols}" height="{rows}">',
                  '  <data encoding="csv">', csv, '</data>', ' </layer>']
    lines += ['</map>', '']
    return "\n".join(lines)
