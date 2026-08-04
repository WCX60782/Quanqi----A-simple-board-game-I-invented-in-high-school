import java.util.*;

public class Play {
    private Board board;
    private int currentPlayer; // 1白子，2黑子
    private boolean gameOver;

    public Play() {
        board = new Board();
        currentPlayer = 2; // 黑子先行
        gameOver = false;
    }
public List<Ring> detectRings(int targetColor) {
        int[][] grid = board.getGrid();
        int size = Board.SIZE;
        boolean[][] external = new boolean[size][size];
        Queue<int[]> queue = new LinkedList<>();
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};

        // ---- 1. 从棋盘边界出发，标记所有可达的“非 targetColor”点（外部区域） ----
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                if ((i == 0 || i == size-1 || j == 0 || j == size-1)
                        && grid[i][j] != targetColor && !external[i][j]) {
                    external[i][j] = true;
                    queue.add(new int[]{i, j});
                }
            }
        }
        while (!queue.isEmpty()) {
            int[] p = queue.poll();
            int x = p[0], y = p[1];
            for (int[] d : dirs) {
                int nx = x + d[0], ny = y + d[1];
                if (board.isValid(nx, ny) && !external[nx][ny] && grid[nx][ny] != targetColor) {
                    external[nx][ny] = true;
                    queue.add(new int[]{nx, ny});
                }
            }
        }

        // ---- 2. 找出所有未被标记的点（内部区域），并进行连通分量划分 ----
        boolean[][] visited = new boolean[size][size];
        List<Ring> rings = new ArrayList<>();

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                // 只处理未被标记且未访问的点（它们属于某个内部区域）
                if (!external[i][j] && !visited[i][j]) {
                    Queue<int[]> q = new LinkedList<>();
                    q.add(new int[]{i, j});
                    visited[i][j] = true;
                    List<int[]> component = new ArrayList<>();
                    boolean touchesBorder = false;

                    while (!q.isEmpty()) {
                        int[] p = q.poll();
                        int x = p[0], y = p[1];
                        component.add(p);
                        if (x == 0 || x == size-1 || y == 0 || y == size-1) {
                            touchesBorder = true;
                        }
                        for (int[] d : dirs) {
                            int nx = x + d[0], ny = y + d[1];
                            if (board.isValid(nx, ny) && !visited[nx][ny] && !external[nx][ny]) {
                                visited[nx][ny] = true;
                                q.add(new int[]{nx, ny});
                            }
                        }
                    }

                    // 如果该分量接触棋盘边界，则不是真正的内部区域，忽略
                    if (touchesBorder) continue;

                    // ---- 3. 提取该内部区域的外边界（与外部区域相邻的 targetColor 棋子） ----
                    List<int[]> boundary = new ArrayList<>();
                    for (int[] p : component) {
                        int x = p[0], y = p[1];
                        if (grid[x][y] == targetColor) {
                            // 检查四邻域是否有外部区域
                            for (int[] d : dirs) {
                                int nx = x + d[0], ny = y + d[1];
                                if (board.isValid(nx, ny) && external[nx][ny]) {
                                    boundary.add(new int[]{x, y});
                                    break;
                                }
                            }
                        }
                    }

                    // ---- 4. 判断该环内部是否有点（即 component 大小 > boundary 大小） ----
                    boolean hasInternal = component.size() > boundary.size();
                    if (!boundary.isEmpty()) {
                        rings.add(new Ring(boundary, hasInternal));
                    }
                }
            }
        }

        return rings;
    }
 
    // 落子操作
    public boolean move(int x, int y) {
    if(gameOver) return false;
    if (!board.canPlace(x, y)) return false;
    board.setPoint(x, y, currentPlayer);

    if (checkWin(currentPlayer)) {
        gameOver = true;
    }else{
        currentPlayer = currentPlayer == 1 ? 2 : 1;
    }
    return true;
}

    //胜利判定

public boolean checkWin(int targetColor) {
    List<Ring> rings = detectRings(targetColor);
        for (Ring ring : rings) {
            if (ring.hasInternalPoint) {
                return true;
            }
        }
        return false;}


    public int getCurrentPlayer() {
        return currentPlayer;
    }

    public Board getBoard() {
        return board;
    }

    public boolean isGameOver(){
        return gameOver;
    }
}