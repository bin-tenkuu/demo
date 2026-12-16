package demo.starter.mybatis.entity;

import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableName;
import demo.core.enums.TimeType;
import lombok.Getter;
import lombok.Setter;

/**
 * @author bin
 * @since 2026/12/16
 */
@Getter
@Setter
@TableName("meas_define")
public class MeasDefine {
    @TableField("meas_key")
    private String measKey;
    @TableField("time_type")
    private TimeType timeType;
    @TableField("name")
    private String name;
    @TableField("table_no")
    private Integer tableNo;
    @TableField("column_no")
    private Integer columnNo;
    @TableField("raw_key")
    private Long rawKey;
    @TableField("history_table_name")
    private String historyTableName;
    @TableField("history_value_name")
    private String historyValueName;
    @TableField("history_quality_name")
    private String historyQualityName;
    @TableField("history_time_name")
    private String historyTimeName;
    @TableField("history_id_name")
    private String historyIdName;
}
