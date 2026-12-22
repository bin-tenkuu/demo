package demo.starter.mybatis.entity;

import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import jakarta.validation.Valid;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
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
@TableName("define_formula")
public class DefineFormula {
    public static final int TYPE_MEAS_KEY = 0;
    public static final int TYPE_STRING = 1;
    public static final int TYPE_NUMBER = 2;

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
    /// 从数据库获取时默认不为null
    @NotNull(message = "参数数量 不能为空")
    @Max(value = 10, message = "参数数量 必须<=10")
    @Min(value = 0, message = "参数数量 必须>=0")
    @TableField(ARG_COUNT)
    private Integer argCount;
    public static final String ARG_COUNT = "arg_count";
    @TableField("arg0")
    private String arg0;
    /// 0-measKey
    /// 1-string
    /// 2-number
    @TableField("type0")
    private Integer type0;
    @TableField("arg1")
    private String arg1;
    @TableField("type1")
    private Integer type1;
    @TableField("arg2")
    private String arg2;
    @TableField("type2")
    private Integer type2;
    @TableField("arg3")
    private String arg3;
    @TableField("type3")
    private Integer type3;
    @TableField("arg4")
    private String arg4;
    @TableField("type4")
    private Integer type4;
    @TableField("arg5")
    private String arg5;
    @TableField("type5")
    private Integer type5;
    @TableField("arg6")
    private String arg6;
    @TableField("type6")
    private Integer type6;
    @TableField("arg7")
    private String arg7;
    @TableField("type7")
    private Integer type7;
    @TableField("arg8")
    private String arg8;
    @TableField("type8")
    private Integer type8;
    @TableField("arg9")
    private String arg9;
    @TableField("type9")
    private Integer type9;

    public String getArg(int n) {
        return switch (n) {
            case 0 -> arg0;
            case 1 -> arg1;
            case 2 -> arg2;
            case 3 -> arg3;
            case 4 -> arg4;
            case 5 -> arg5;
            case 6 -> arg6;
            case 7 -> arg7;
            case 8 -> arg8;
            case 9 -> arg9;
            default -> throw new IllegalArgumentException();
        };
    }

    public int getType(int n) {
        var i = switch (n) {
            case 0 -> type0;
            case 1 -> type1;
            case 2 -> type2;
            case 3 -> type3;
            case 4 -> type4;
            case 5 -> type5;
            case 6 -> type6;
            case 7 -> type7;
            case 8 -> type8;
            case 9 -> type9;
            default -> throw new IllegalArgumentException();
        };
        return i == null ? 0 : i;
    }
}
