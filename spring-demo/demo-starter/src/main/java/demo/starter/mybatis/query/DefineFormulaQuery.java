package demo.starter.mybatis.query;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import demo.core.model.Query;
import demo.starter.mybatis.entity.DefineFormula;
import lombok.Getter;
import lombok.Setter;
import org.springframework.util.StringUtils;

/**
 * @author bin
 * @since 2026/12/16
 */
@Getter
@Setter
public class DefineFormulaQuery extends Query<DefineFormula> {
    private String description;
    private Integer argCount;

    @Override
    public QueryWrapper<DefineFormula> toQuery() {
        return buildQuery()
                .like(StringUtils.hasLength(description), DefineFormula.DESCRIPTION, description)
                .eq(argCount != null, DefineFormula.ARG_COUNT, argCount)
                ;
    }
}
