local this = script.object

local splats
function OnStart()
	splats = {
		background = { "%background%" },
		splats = {
			"%splats%",
		},
	}

	local bg = game.InstantiateClientUIControl("%controlId%", this)
	bg.sizeDeltaX = splats.background[5]
	bg.sizeDeltaY = splats.background[6]

	bg:SetImage(Enum.ImageSource.StaticReference, 100001)
	bg.imageColor = Color(splats.background[1], splats.background[2], splats.background[3], splats.background[4])
	bg.imageType = Enum.ImageType.Stretch
	bg.enableMask = false
	bg.fillType = Enum.ImageFillType.Unused

	script:EnableUpdate(true)
end

local idx = 1
function OnUpdate()
	local mount = game.InstantiateClientUIControl("%grpControlId%", this)

	local idx_to = math.min(#splats.splats, idx + "%perFrameMax%")
	for i = idx, idx_to, 1 do
		local v = splats.splats[i]
		local img = game.InstantiateClientUIControl("%controlId%", mount)

		img.anchoredPositionX = v[1]
		img.anchoredPositionY = v[2]
		img.sizeDeltaX = v[3]
		img.sizeDeltaY = v[4]
		img.localRotationZ = v[5]
		img.localScaleX = v[10]
		img.localScaleY = v[11]

		img:SetImage(Enum.ImageSource.StaticReference, 106057)
		img.imageColor = Color(v[6], v[7], v[8], v[9])
		img.imageType = Enum.ImageType.Stretch
		img.enableMask = false
		img.fillType = Enum.ImageFillType.Unused
	end
	idx = idx_to

	mount:SetActive(true)
	if idx == #splats.splats then
		script:EnableUpdate(false)
	end
end
