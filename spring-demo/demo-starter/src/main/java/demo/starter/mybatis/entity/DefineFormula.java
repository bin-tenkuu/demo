package demo.starter.mybatis.entity;

import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import jakarta.validation.Valid;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotEmpty;
import lombok.Getter;
import lombok.Setter;

/**
 * @author bin
 * @since 2026/12/16
 */
@Getter
@Setter
@Valid
@TableName("define_formula")
public class DefineFormula {
    @TableId(ID)
    private Long id;
    public static final String ID = "id";
    @NotEmpty(message = "公式描述 不能为空")
    @TableField(DESCRIPTION)
    private String description;
    public static final String DESCRIPTION = "description";
    @NotEmpty(message = "公式脚本 不能为空")
    @TableField("lua_script")
    private String luaScript;
    @Max(value = 9, message = "参数数量 必须<=9")
    @Min(value = 0, message = "参数数量 必须>=0")
    @TableField(ARG_COUNT)
    private Integer argCount;
    public static final String ARG_COUNT = "arg_count";
    @TableField("arg0")
    private String arg0;
    @TableField("arg1")
    private String arg1;
    @TableField("arg2")
    private String arg2;
    @TableField("arg3")
    private String arg3;
    @TableField("arg4")
    private String arg4;
    @TableField("arg5")
    private String arg5;
    @TableField("arg6")
    private String arg6;
    @TableField("arg7")
    private String arg7;
    @TableField("arg8")
    private String arg8;
    @TableField("arg9")
    private String arg9;

    public String[] getArgs() {
        var arr = new String[argCount + 1];
        switch (argCount) {
            case 9:
                arr[9] = arg9;
            case 8:
                arr[8] = arg8;
            case 7:
                arr[7] = arg7;
            case 6:
                arr[6] = arg6;
            case 5:
                arr[5] = arg5;
            case 4:
                arr[4] = arg4;
            case 3:
                arr[3] = arg3;
            case 2:
                arr[2] = arg2;
            case 1:
                arr[1] = arg1;
            case 0:
                arr[0] = arg0;
            default:
                break;
        }
        return arr;
    }
}
