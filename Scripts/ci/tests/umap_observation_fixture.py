def control_rows():
    """Synthetic capture with the public fixtures' shapes and no numerical oracle."""
    return {name: {'coordinates': [1] * (points * 2), 'distances': [1] * (points * 15),
                   'neighborIndices': list(range(15)) * points, 'rowOffsets': list(range(0, (points + 1) * 15, 15))}
            for name, points in [('pca-sketch', 300), ('pruned-multiblock', 513)]}


def pca_rows():
    rows = {}
    for name, n, d, k in [('exactSmall', 8, 6, 2), ('exactTall', 40, 10, 4), ('exactSquare', 12, 12, 11),
                          ('sketchTall', 300, 24, 2), ('sketchLarge', 600, 64, 5), ('sketchWide', 20, 64, 3),
                          ('uncentered', 300, 24, 3), ('noPower', 300, 24, 3)]:
        fields = {field: [0] * (n * k) for field in ('batch', 'single', 'oneShot.projected')}
        for prefix in ('fit', 'oneShot'):
            for field, size in [('mean', d), ('variance', k), ('ratio', k), ('components', k * d)]:
                fields[prefix + '.' + field] = [0] * size
        rows[name] = fields
    return rows
