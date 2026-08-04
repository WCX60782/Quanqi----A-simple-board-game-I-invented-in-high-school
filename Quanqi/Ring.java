import java.util.List;

public class Ring {
        public List<int[]> boundary;        // 环上的棋子坐标（按顺序未保证，但为闭合回路）
        public boolean hasInternalPoint;    // 环内部是否至少有一个交叉点（非环上点）

        public Ring(List<int[]> boundary, boolean hasInternalPoint) {
            this.boundary = boundary;
            this.hasInternalPoint = hasInternalPoint;
        }
    }