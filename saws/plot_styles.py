import re
import seaborn as sns


class PlotStyler:
    def __init__(self, style: str | None = None):
        self.style = style
        self.color_map = {}
        self.color_iterator = iter(sns.color_palette("deep"))

    def get_style_args(self, run_name: str) -> dict:
        """
        Returns the style arguments for the given run_name and style_type.
        """
        style_args = {}
        if self.style == "v1":
            style_args["color"] = self._get_color(run_name)

            if "mup" in run_name:
                style_args["linestyle"] = "-"
            elif "sp" in run_name:
                style_args["linestyle"] = "--"

            if "W" in run_name:
                style_args["marker"] = "v"
                style_args["markersize"] = 6
                style_args["markerfacecolor"] = 'white'
                style_args["markeredgewidth"] = 1.5
                style_args["markeredgecolor"] = style_args["color"]

        return style_args

    def _get_color(self, run_name: str) -> str:
        """
        Returns the color for the given run_name.
        """
        pattern = r'\[(.*)\]'
        match = re.search(pattern, run_name)
        assert match is not None, f"The scale must be specified following {pattern}, this is not the case for: {run_name}."

        scales = match.group(1)
        if scales not in self.color_map:
            self.color_map[scales] = next(self.color_iterator)

        return self.color_map[scales]
