package demo.starter.mybatis.entity;

import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import demo.core.enums.TimeType;
import jakarta.validation.Valid;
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
@TableName("define_formula_arg")
public class DefineFormulaArg {
    @TableId("id")
    private Long id;
    @NotNull(message = "公式定义Id 必填")
    @TableField("formula_id")
    private Long formulaId;
    @NotNull(message = "时间类型 必填")
    @TableField(TIME_TYPE)
    private TimeType timeType;
    public static final String TIME_TYPE = "time_type";
    @TableField("out_key")
    private String outKey;
    @TableField("in_key0")
    private String inKey0;
    @TableField("in_key1")
    private String inKey1;
    @TableField("in_key2")
    private String inKey2;
    @TableField("in_key3")
    private String inKey3;
    @TableField("in_key4")
    private String inKey4;
    @TableField("in_key5")
    private String inKey5;
    @TableField("in_key6")
    private String inKey6;
    @TableField("in_key7")
    private String inKey7;
    @TableField("in_key8")
    private String inKey8;
    @TableField("in_key9")
    private String inKey9;

    public String[] getInKeys(int argCount) {
        var arr = new String[argCount];
        switch (argCount) {
            case 10:
                arr[9] = inKey9;
            case 9:
                arr[8] = inKey8;
            case 8:
                arr[7] = inKey7;
            case 7:
                arr[6] = inKey6;
            case 6:
                arr[5] = inKey5;
            case 5:
                arr[4] = inKey4;
            case 4:
                arr[3] = inKey3;
            case 3:
                arr[2] = inKey2;
            case 2:
                arr[1] = inKey1;
            case 1:
                arr[0] = inKey0;
            case 0:
            default:
                break;
        }
        return arr;
    }
}
