package demo.starter.mybatis.query;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import demo.core.enums.TimeType;
import demo.core.model.Query;
import demo.starter.mybatis.entity.DefineMeas;
import lombok.Getter;
import lombok.Setter;
import org.springframework.util.StringUtils;

/**
 * @author bin
 * @since 2026/12/16
 */
@Getter
@Setter
public class DefineMeasQuery extends Query<DefineMeas> {
    private String measKey;
    private TimeType timeType;
    private String name;
    private Integer tableNo;
    private Integer columnNo;
    private String rawKey;

    @Override
    public QueryWrapper<DefineMeas> toQuery() {
        return buildQuery()
                .eq(StringUtils.hasLength(measKey), DefineMeas.MEAS_KEY, measKey)
                .eq(timeType != null, DefineMeas.TIME_TYPE, timeType)
                .like(StringUtils.hasLength(name), DefineMeas.NAME, name)
                .eq(tableNo != null, DefineMeas.TABLE_NO, tableNo)
                .eq(columnNo != null, DefineMeas.COLUMN_NO, columnNo)
                .eq(StringUtils.hasLength(rawKey), DefineMeas.RAW_KEY, rawKey)
                ;
    }
}
