import javax.swing.*;
import java.awt.*;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;

public class Frame extends JFrame {
    // 每个交叉点像素大小
    private static final int CELL_SIZE = 12;
    private static final int SIZE = Board.SIZE;
    private final Play game;
    private JPanel boardPanel;
    private JLabel statusLabel;

    public Frame() {
        game = new Play();
        initUI();
    }

    private void initUI() {
        setTitle("圈棋");
        setDefaultCloseOperation(EXIT_ON_CLOSE);
        setResizable(false);

        // 状态栏
        statusLabel = new JLabel("当前玩家：黑子");

        boardPanel = new JPanel() {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                drawBoard(g);
            }
        };
        boardPanel.setPreferredSize(new Dimension(CELL_SIZE * SIZE, CELL_SIZE * SIZE));
        boardPanel.setBackground(new Color(222, 184, 135));

        // 鼠标点击落子
boardPanel.addMouseListener(new MouseAdapter() {
    @Override
    public void mousePressed(MouseEvent e) {
        // 计算距离最近的交叉点
        int x = Math.round((float) e.getX() / CELL_SIZE);
        int y = Math.round((float) e.getY() / CELL_SIZE);
        // 防止坐标越界
        x = Math.max(0, Math.min(x, Board.SIZE - 1));
        y = Math.max(0, Math.min(y, Board.SIZE - 1));
        
        boolean ok = game.move(x, y);
        if (ok) {
            refreshStatus();
            boardPanel.repaint();
        }
    }
});

        add(statusLabel, BorderLayout.NORTH);
        add(boardPanel, BorderLayout.CENTER);
        pack();
        setLocationRelativeTo(null);
    }

    // 绘制棋盘、棋子
    private void drawBoard(Graphics g) {
        Graphics2D g2 = (Graphics2D) g;
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        Board board = game.getBoard();

        // 画网格线
        g.setColor(Color.BLACK);
        for (int i = 0; i < SIZE; i++) {
            g.drawLine(i * CELL_SIZE, 0, i * CELL_SIZE, CELL_SIZE * (SIZE - 1));
            g.drawLine(0, i * CELL_SIZE, CELL_SIZE * (SIZE - 1), i * CELL_SIZE);
        }

        // 绘制棋子
        int r = CELL_SIZE / 2 - 1;
        for (int x = 0; x < SIZE; x++) {
            for (int y = 0; y < SIZE; y++) {
                int color = board.getPoint(x, y);
                if (color == 0) continue;
                int px = x * CELL_SIZE - r;
                int py = y * CELL_SIZE - r;
                if (color == 1) {
                    g.setColor(Color.WHITE);
                } else {
                    g.setColor(Color.BLACK);
                }
                g.fillOval(px, py, r * 2, r * 2);
                g.setColor(Color.GRAY);
                g.drawOval(px, py, r * 2, r * 2);
            }
        }
    }

    // 更新顶部状态栏文字
    private void refreshStatus() {
    if (game.isGameOver()) {
        int winner = game.getCurrentPlayer();
        String winName = winner == 1 ? "白子" : "黑子";
        statusLabel.setText("游戏结束！" + winName + "胜利！");
        
        
    } else {
        String player = game.getCurrentPlayer() == 1 ? "白子" : "黑子";
        statusLabel.setText("当前玩家：" + player);
    }
}

    
}

    