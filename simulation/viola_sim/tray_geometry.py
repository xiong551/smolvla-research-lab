"""Shared free-cell and divider geometry, in world XY metres."""


def tray_cells(config):
    count = config.get("box_compartments", 1)
    axis = config.get("box_partition_axis", 1)
    if not isinstance(count, int) or count < 1 or axis not in (0, 1):
        raise ValueError("Invalid tray compartment count or axis")
    span = config["box_inner_xy_m"]
    thickness = config.get("box_partition_thickness_m", config["box_wall_thickness_m"])
    free = (span[axis]-(count-1)*thickness)/count
    if free <= 0 or thickness <= 0:
        raise ValueError("Tray dividers leave no free compartment space")
    cells = []
    for i in range(count):
        center = list(config["box_center_xy"])
        center[axis] += -span[axis]/2+free/2+i*(free+thickness)
        size = list(span)
        size[axis] = free
        cells.append({"index": i, "center_xy": center, "inner_xy_m": size})
    return cells


def tray_dividers(config):
    cells = tray_cells(config)
    axis = config.get("box_partition_axis", 1)
    thickness = config.get("box_partition_thickness_m", config["box_wall_thickness_m"])
    dividers = []
    for left, right in zip(cells, cells[1:]):
        center = list(config["box_center_xy"])
        center[axis] = (left["center_xy"][axis]+left["inner_xy_m"][axis]/2+right["center_xy"][axis]-right["inner_xy_m"][axis]/2)/2
        size = list(config["box_inner_xy_m"])
        size[axis] = thickness
        dividers.append({"index": left["index"], "center_xy": center, "size_xy_m": size})
    return dividers
