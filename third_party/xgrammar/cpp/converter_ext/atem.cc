/*!
 * \file xgrammar/converter_ext/atem.cc
 * \brief Muse Glimmer's ATEM parameter format (Infernix).
 */
#include "../json_schema_converter_ext.h"

namespace xgrammar {
namespace converter_ext {

XMLWrapper GetAtemXMLWrapper() {
  return {"<atem:parameter name=\"", "\">", "", "</atem:parameter>\n"};
}

}  // namespace converter_ext
}  // namespace xgrammar
