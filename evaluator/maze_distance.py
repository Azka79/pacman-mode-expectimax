from collections import deque
import numpy as np

_GLOBAL_DIST_CACHE = {}

class MazeDistanceCache:
    __slots__ = ('width', 'height', 'grid')

    def __init__(self, walls):
        self.width = walls.width
        self.height = walls.height
        self.grid = np.full((self.width, self.height, self.width, self.height), 999, dtype=np.int16)
        self._precompute(walls)

    def _precompute(self, walls):
        valid_cells = [
            (x, y) for x in range(self.width) for y in range(self.height)
            if not walls[x][y]
        ]
        for sx, sy in valid_cells:
            dist_map = self.grid[sx, sy]
            dist_map[sx, sy] = 0
            q = deque([(sx, sy, 0)])
            while q:
                cx, cy, d = q.popleft()
                nd = d + 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height and not walls[nx][ny]:
                        if dist_map[nx, ny] == 999:
                            dist_map[nx, ny] = nd
                            q.append((nx, ny, nd))

    def get_distance(self, pos1: tuple, pos2: tuple) -> int:
        return int(self.grid[int(pos1[0]), int(pos1[1]), int(pos2[0]), int(pos2[1])])


def get_maze_distance_cache(state) -> MazeDistanceCache:
    walls = state.getWalls()
    key = (walls.width, walls.height, hash(str(walls)))
    if key not in _GLOBAL_DIST_CACHE:
        _GLOBAL_DIST_CACHE[key] = MazeDistanceCache(walls)
    return _GLOBAL_DIST_CACHE[key]