package demo.apt;

import java.lang.annotation.*;

/**
 * @author bin
 * @since 2026/09/28
 */
@Documented
@Target({ElementType.TYPE, ElementType.FIELD, ElementType.PACKAGE})
@Retention(RetentionPolicy.RUNTIME)
public @interface D5000 {
    short no();

    String name();

    String nameChn() default "";
}
