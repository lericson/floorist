import argparse
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Callable, TypeVar

import numpy as np

from .floorplans import FloorPlan, Line, Space, show_all

log = logging.getLogger(__name__)
T = TypeVar('T')


def N(v: T | None) -> T:
    "v is not None"
    assert v is not None
    return v


def load_xml(filepath: Path, *, rescale_si: bool = True) -> FloorPlan:
    tree = ET.parse(filepath)
    root = tree.getroot()

    domain = N(N(root.find('Domain[@name]')).get('name'))
    scale_attrs = N(root.find('Scale')).attrib

    fp = FloorPlan(domain=domain,
                   scale_pixels=float(scale_attrs['PixelDistance']),
                   scale_meters=float(scale_attrs['RealDistance']),
                   floor_name=root.get('FloorName'),
                   building_name=root.get('BuildingName'),
                   filepath=filepath)

    scale = fp.scale if rescale_si else 1.0

    for space_el in root.findall('space'):

        attrs = N(space_el.find('contour/centroid')).attrib
        centroid = np.r_[float(attrs['x']), float(attrs['y'])] / scale

        space = Space(name=N(space_el.get('name')),
                      kind=space_el.get('type') or None,
                      centroid=centroid)

        for ls_el in space_el.findall('contour/linesegment'):
            attrs = ls_el.attrib
            start = np.r_[float(attrs['x1']), float(attrs['y1'])] / scale
            end   = np.r_[float(attrs['x2']), float(attrs['y2'])] / scale
            line  = Line(start, end,
                         kind=N(attrs['type']),
                         portal=attrs['target'] or None)
            space.lines.append(line)

        for portal_el in space_el.findall('portal[@target]'):
            space.portals.append(N(portal_el.get('target')))

        fp.spaces.append(space)
        fp.space_map[space.name] = space

    fp._add_walls_for_liminal_space()

    return fp


def dump_svg(floorplan: FloorPlan,
             file,
             *,
             image_path: Path | None = None,
             image_href: str = 'embed',
             xml_declaration: bool = True,
             encoding: str = 'unicode'):

    assert not bool(image_path) or bool(image_href)

    fp = floorplan

    if image_path is None:
        p1, p2 = fp.get_extents()
        pmid = 0.5*(p1 + p2)
        dp   = 0.5*(p2 - p1)
        dp  *= 1.00
        p1, p2 = pmid - dp, pmid + dp
        (x1, y1), (x2, y2) = p1, p2
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(image_path)
        im_w, im_h = im.size
        x1, y1, x2, y2 = 0, 0, im_w/fp.scale, im_h/fp.scale

    attrs = {'xmlns': 'http://www.w3.org/2000/svg',
             'viewBox': f'{x1} {y1} {x2-x1} {y2-y1}',
             'xmlns:xlink': 'http://www.w3.org/1999/xlink',
             'xmlns:fp': 'http://lericson.se/ns/kth-floorplan',
             'fp:building': N(fp.building_name),
             'fp:floor': N(fp.floor_name),
             'fp:domain': N(fp.domain),
             'fp:pixeldistance': str(fp.scale_pixels),
             'fp:realdistance': str(fp.scale_meters)}
    svg_el = ET.Element('svg', attrib=attrs)

    style_el = ET.SubElement(svg_el, 'style')
    style_el.text = """
    line { stroke: black; stroke-width: 0.06px; }
    line.wall    { stroke: hsl(  0, 100%, 75%); }
    line.liminal { stroke: hsl(180, 100%, 75%); }
    line.window  { stroke: hsl(115, 100%, 75%); }
    line.portal  { stroke: hsl(300, 100%, 75%); }
    text { text-anchor: middle; font-size: 0.8px; z-index: 100; }
    path.interior { fill: hsl(200, 100%, 75%); fill-opacity: 0.80; }
    """

    if image_href is not None:
        assert image_path is not None
        if image_href == 'embed':
            from base64 import b64encode
            image_href = 'data:image/png;base64,' + str(b64encode(image_path.read_bytes()), 'ascii')
        attrs = {'xlink:href': str(image_href),
                 'x': '0',
                 'y': '0',
                 'preserveAspectRatio': 'none',
                 'width': str(im_w/fp.scale),
                 'height': str(im_h/fp.scale)}
        ET.SubElement(svg_el, 'image', attrs)

    for space in fp.spaces:

        attrs = {'fp:space_name': space.name,
                 'id': 'space_' + space.name}
        if space.kind:
            attrs['fp:space_type'] = space.kind.casefold()
            attrs['class'] = space.kind.casefold()

        g_el = ET.SubElement(svg_el, 'g', attrib=attrs)

        if space.lines:
            d = ' '.join(f'{"M" if i == 0 else "L"} {x} {y}'
                         for pl in space.get_polylines()
                         for i, (x, y) in enumerate(pl))
            ET.SubElement(g_el, 'path', **{'class': 'interior'}, d=d)
            if (centroid := space.get_centroid()) is not None:
                x, y = centroid
                text_el = ET.SubElement(g_el, 'text', x=str(x), y=str(y))
                text_el.text = space.name.rsplit('_', 1)[-1]

        for line in space.lines:
            attrs = {'x1': str(line.start[0]),
                     'y1': str(line.start[1]),
                     'x2': str(line.end[0]),
                     'y2': str(line.end[1]),
                     'class': line.kind.casefold(),
                     'fp:kind': line.kind.casefold()}
            if line.portal:
                attrs['fp:portal'] = line.portal
            ET.SubElement(g_el, 'line', attrib=attrs)

        for portal in space.portals:
            attrs = {'fp:name': portal}
            ET.SubElement(g_el, 'fp:portal', attrib=attrs)

    tree = ET.ElementTree(svg_el)
    ET.indent(tree)
    svg_el.tail = '\n'
    if file is not None:
        tree.write(file, xml_declaration=xml_declaration, encoding=encoding)
    return tree


def load_svg(filepath: Path) -> FloorPlan:
    ET.register_namespace('fp', 'http://lericson.se/ns/kth-floorplan')
    ET.register_namespace('', 'http://www.w3.org/2000/svg')

    tree = ET.parse(filepath)
    root = tree.getroot()

    qnames, namespaces = ET._namespaces(root)  # type: ignore[attr-defined]
    def visit(el):
        el.tag = qnames[el.tag]
        el.attrib = {qnames[k]: v for k, v in el.attrib.items()}
        for subel in el:
            visit(subel)
    visit(root)

    fp = FloorPlan(filepath=filepath,
                   building_name=root.attrib['fp:building'],
                   floor_name=root.attrib['fp:floor'],
                   domain=root.attrib['fp:domain'],
                   scale_pixels=float(root.attrib['fp:pixeldistance']),
                   scale_meters=float(root.attrib['fp:realdistance']))

    for space_el in root.findall('g'):

        sp = Space(name=space_el.attrib['fp:space_name'],
                   kind=space_el.attrib.get('fp:space_type'),
                   centroid=None)

        for line_el in space_el.findall('line'):
            p1 = np.r_[float(line_el.attrib['x1']), float(line_el.attrib['y1'])]
            p2 = np.r_[float(line_el.attrib['x2']), float(line_el.attrib['y2'])]
            kind   = line_el.attrib['fp:kind']
            portal = line_el.attrib.get('fp:portal')
            line = Line(start=p1, end=p2, kind=kind, portal=portal)
            sp.lines.append(line)

        for portal_el in space_el:
            if portal_el.tag == 'fp:portal':
                sp.portals.append(portal_el.attrib['fp:name'])

        fp.spaces.append(sp)

    return fp


_loaders: dict[str, Callable[[Path], FloorPlan]]
_loaders = {'.xml': load_xml,
            '.svg': load_svg}


def load(filepath: str | Path) -> FloorPlan:
    filepath = Path(filepath)
    return _loaders[filepath.suffix](filepath)


def search(dirpath: Path) -> List[Path]:
    filepaths  = list(dirpath.glob('**/*.xml'))
    filepaths += list(dirpath.glob('**/*.svg'))
    return filepaths


def load_all(filepaths: List[Path], *, deduplicate=True, raise_on_error=False) -> List[FloorPlan]:

    if len(filepaths) == 1 and filepaths[0].is_dir():
        dirpath = filepaths[0]
        log.info('%s is a directory, searching it for XML and SVG files', dirpath)
        filepaths = search(dirpath)

    results: list[FloorPlan] = []
    seen: dict[str, FloorPlan] = {}
    for i, filepath in enumerate(filepaths):
        log.info(f'loading %d/%d: {filepath}', i+1, len(filepaths))
        try:
            fp = load(filepath)
        except Exception:
            if raise_on_error:
                raise
            log.exception(f'did not load {filepath}')
        else:
            key = f'{fp.domain}/{fp.building_name}/{fp.floor_name}'
            if key in seen:
                log.error('loading same floorplan multiple times: %s', key)
                log.error('previous file: %s', seen[key].filepath)
            seen[key] = fp
            results.append(fp)

    results = list(seen.values()) if deduplicate else results
    log.info('loaded %d floorplans', len(results))
    return results


def xml2svg(floorplan, *,
            out_suffix='.svg',
            force=False,
            image_suffix='.png',
            image_href_format='{image.name}'.format):

    out_filepath = floorplan.filepath.with_suffix(out_suffix)

    log.info('creating svg %s', out_filepath)

    if out_filepath == floorplan.filepath:
        log.error('input floorplan and output svg is the same file')
        return

    if not force and out_filepath.exists():
        log.error('output file exists, require --force to override')
        return

    image_path = out_filepath.with_suffix(image_suffix)
    image_href = image_href_format(image=image_path)
    if not image_path.exists():
        log.warning('no reference image file found (looked for: %s)', image_path)
        image_path = None
        image_href = None

    out_filepath_tmp = out_filepath.with_suffix(out_suffix + '.tmp')
    try:
        with open(out_filepath_tmp, 'w') as out_file:
            dump_svg(floorplan, out_file,
                     image_path=image_path,
                     image_href=image_href)
    except Exception:
        out_filepath_tmp.unlink()
        raise
    else:
        out_filepath_tmp.rename(out_filepath)


_ap = argparse.ArgumentParser()
_ap_sub = _ap.add_subparsers(dest='command')
_ap.add_argument('--debug', '-d', default=False, action='store_true')
_ap.add_argument('--allow-duplicates', default=False, action='store_true')

_ap_show    = _ap_sub.add_parser('show')
_ap_show.add_argument('filenames', nargs='+', type=Path, help='XML or SVG files to show')

_ap_xml2svg = _ap_sub.add_parser('xml2svg')
_ap_xml2svg.add_argument('--force', '-f', default=False, action='store_true', help='Overwrite existing')
_ap_xml2svg.add_argument('filenames', nargs='+', type=Path, help='XML files to show convert')
#_ap_svg2xml = _ap_sub.add_parser('svg2xml')


def main():
    import logcolor  # type: ignore
    args = _ap.parse_args()
    logcolor.basic_config(level=logging.DEBUG if args.debug else logging.INFO)

    #filepaths = [Path(p) for p in args.filenames]
    floorplans = load_all(args.filenames, deduplicate=not args.allow_duplicates)

    if args.command == 'show':
        show_all(floorplans)
    elif args.command == 'xml2svg':
        for floorplan in floorplans:
            xml2svg(floorplan, force=args.force)
    elif args.command == 'svg2xml':
        raise NotImplementedError
        #out = fp.filepath.with_suffix('.xml')
        #dump_xml(floorplan, out_file)
    #load_svg(fns[0])


if __name__ == "__main__":
    main()
