package demo.starter.mybatis.model;

import java.util.List;

/**
 * @author bin
 * @since 2026/12/17
 */
public record FormulaGraph(List<Node> nodes, List<Edge> edges) {
    public record Node(
            String id,
            Long formulaId,
            Long argId,
            String description,
            Integer argCount,
            String outKey,
            List<String> inKeys
    ) {
    }

    public record Edge(
            String from,
            String to,
            String measKey,
            Integer index
    ) {
    }
}
