package demo.starter.mybatis.entity;

import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import demo.core.enums.TimeType;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;
import lombok.Getter;
import lombok.Setter;

/**
 * @author bin
 * @since 2026/12/16
 */
@Getter
@Setter
@Valid
@TableName("define_meas")
public class DefineMeas implements Cloneable{
    @TableId
    private Long id;
    @NotEmpty(message = "测点ID 必填")
    @TableField(MEAS_KEY)
    private String measKey;
    public static final String MEAS_KEY = "meas_key";
    @NotNull(message = "时间类型 必填")
    @TableField(TIME_TYPE)
    private TimeType timeType;
    public static final String TIME_TYPE = "time_type";
    @TableField(NAME)
    private String name;
    public static final String NAME = "name";
    @TableField(TABLE_NO)
    private Integer tableNo;
    public static final String TABLE_NO = "table_no";
    @TableField(COLUMN_NO)
    private Integer columnNo;
    public static final String COLUMN_NO = "column_no";
    @TableField(RAW_KEY)
    private String rawKey;
    public static final String RAW_KEY = "raw_key";
    @NotEmpty(message = "采样表名 必填")
    @TableField(HISTORY_TABLE_NAME)
    private String historyTableName;
    public static final String HISTORY_TABLE_NAME = "history_table_name";
    @NotEmpty(message = "采样表值字段 必填")
    @TableField(HISTORY_VALUE_NAME)
    private String historyValueName;
    public static final String HISTORY_VALUE_NAME = "history_value_name";
    @TableField(HISTORY_QUALITY_NAME)
    private String historyQualityName;
    public static final String HISTORY_QUALITY_NAME = "history_quality_name";
    @NotEmpty(message = "采样表时间字段 必填")
    @TableField(HISTORY_TIME_NAME)
    private String historyTimeName;
    public static final String HISTORY_TIME_NAME = "history_time_name";
    @TableField(HISTORY_ID_NAME)
    private String historyIdName;
    public static final String HISTORY_ID_NAME = "history_id_name";

    @Override
    public DefineMeas clone() {
        try {
            return (DefineMeas) super.clone();
        } catch (CloneNotSupportedException e) {
            throw new AssertionError();
        }
    }
}
