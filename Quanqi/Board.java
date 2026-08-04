public class Board {
    // 棋盘尺寸 65*65 交叉点
    public static final int SIZE = 65;
    // 空点:0 白子:1 黑子:2
    private int[][] grid;
    // 中心点坐标
    public static final int CENTER = 32;

    public Board() {
        grid = new int[SIZE][SIZE];
        // 中心预先放置白子
        grid[CENTER][CENTER] = 1;
    }

    // 获取点位状态
    public int getPoint(int x, int y) {
        if (!isValid(x, y)) return -1;
        return grid[x][y];
    }

    // 设置棋子
    public boolean setPoint(int x, int y, int color) {
        if (!canPlace(x, y)) return false;
        grid[x][y] = color;
        return true;
    }

    // 判断坐标是否在棋盘范围内
    public boolean isValid(int x, int y) {
        return x >= 0 && x < SIZE && y >= 0 && y < SIZE;
    }

    // 判断是否可以落子：空位 + 上下左右存在棋子
    public boolean canPlace(int x, int y) {
        if (!isValid(x, y)) return false;
        if (grid[x][y] != 0) return false;

        // 四个方向
        int[][] dir = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] d : dir) {
            int nx = x + d[0];
            int ny = y + d[1];
            if (isValid(nx, ny) && grid[nx][ny] != 0) {
                return true;
            }
        }
        return false;
    }

    public int[][] getGrid() {
        return grid;
    }
}
