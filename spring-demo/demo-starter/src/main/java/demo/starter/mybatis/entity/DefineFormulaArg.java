package demo.starter.mybatis.entity;

import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import jakarta.validation.Valid;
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
    @TableField("formula_id")
    private Long formulaId;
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
}
