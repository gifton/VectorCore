def control_rows():
    """Synthetic capture with the public fixtures' shapes and no numerical oracle."""
    return {name: {'coordinates': [1] * (points * 2), 'distances': [1] * (points * 15),
                   'neighborIndices': list(range(15)) * points, 'rowOffsets': list(range(0, (points + 1) * 15, 15))}
            for name, points in [('pca-sketch', 300), ('pruned-multiblock', 513)]}
