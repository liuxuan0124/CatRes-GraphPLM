#!usr/bin/perl -w
#####################################################################################
#对一个特征进行窗口化，需要参数win_site,feature_num,@feature,
#返回窗口化后的数组
#####################################################################################
package feature_win;
BEGIN{}

sub feature_win
{
	my($win_size,@feature)=@_;       ###有hash,数组和标量的时候，标量放到前面	
	my @feature_win=();             ###存放最后的结果作为返回值
	my @feature_raw=();             ###存放一行的结果
	my $i=0;
	my $j=0;
	my $flag=0;
	my $chain_len=scalar(@feature);
	my $fea_num=0;
	
	if($#{$feature[0]}+1>0)                ####判断一行的特征数目
	{
		$fea_num=$#{$feature[0]}+1;
	}
	else
	{
		$fea_num=1;
	}
	
	if($fea_num==1)      ####每行只有一个特征的时候
	{
		for($i=0;$i<$chain_len;$i++)
		{
			@feature_raw=();
			$flag=0;
			if($i<=$win_size)  #####在左端
			{
				for($j=$i-$win_size;$j<0;$j++)
				{
					$feature_raw[$flag]=0;
					$flag++;
				}
				for($j=0;$j<($win_size+$i+1);$j++)
				{
					$feature_raw[$flag]=$feature[$j];
					$flag++;
				}
			}
			
			if($win_size<$i&&$i<$chain_len-$win_size-1)  #####在中间
			{
				for($j=$i-$win_size;$j<$i+$win_size+1;$j++)
				{
					$feature_raw[$flag]=$feature[$j];
					$flag++;
				}
			}
			
			if(($chain_len-$i-1)<=$win_size)    #####在右端
			{
				for($j=$i-$win_size;$j<$chain_len;$j++)
				{
					$feature_raw[$flag]=$feature[$j];
					$flag++;
				}
				for($j=$chain_len;$j<$i+$win_size+1;$j++)
				{
					$feature_raw[$flag]=0;
					$flag++;
				}
			}
			
			if($win_size==0)
			{
				push (@feature_win,@feature_raw);	        ###当@feature——raw只有一维的时候要特殊处理
			}
			else
			{
				push @feature_win,[@feature_raw];	
			}
				
		}		
	}
	
	if($fea_num>1)   #####一行的特征大于1个的时候，实际是$win_size个
	{
		my @fea_win=();
		my $fea_pos=0;
		for($i=0;$i<$chain_len;$i++)
		{
			@fea_win=();
			$fea_pos=0;
			if($i<=$win_size)       ####在右端
			{
				for(my $position=($i-$win_size);$position<($i+$win_size+1);$position++)    ####循环整个窗口的长度
				{
					if($position<0)
	 				{
	 					for($j=0;$j<$fea_num;$j++)
	 					{
	 						$fea_win[$fea_pos]=0;
	 						#print $fea_pos," ",$fea_win[$fea_pos],"   ";
	 						$fea_pos++;
	 					}
	 				}
	 				else
	 				{
	 					for(my $k=0;$k<$fea_num;$k++)
	 					{
	 						$fea_win[$fea_pos]=$feature[$position][$k];
	 						#print $fea_pos," ",$fea_win[$fea_pos],"   ";
	 						$fea_pos++;
	 					}
	 				}
				}
			}
			
			if(($chain_len-$i-1)<=$win_size)   ####在蛋白质的右端
			{
				my $fea_pos=0;
	 			for(my $position=($i-$win_size);$position<($i+$win_size+1);$position++)    ####循环整个窗口的长度
	 			{
	 				if($position<$chain_len)
	 				{
	 					for($j=0;$j<$fea_num;$j++)
	 					{
	 						$fea_win[$fea_pos]=$feature[$position][$j];
	 						#print $fea_pos," ",$fea_win[$fea_pos],"   ";
	 						$fea_pos++;
	 					}
	 				}
	 				else
	 				{
	 					for($j=0;$j<$fea_num;$j++)
	 					{
	 						$fea_win[$fea_pos]=0;
	 						#print $fea_pos," ",$fea_win[$fea_pos],"   ";
	 						$fea_pos++;
	 					}
	 				}
	 			}
			}
			
			if(($win_size<$i)&&($i<($chain_len-1-$win_size)))      ###在中间
	 		{
	 			my $fea_pos=0;
	 			for(my $position=($i-$win_size);$position<($i+$win_size+1);$position++)    ####循环整个窗口的长度
	 			{
	 				for($k=0;$k<$fea_num;$k++)
	 				{
	 					$fea_win[$fea_pos]=$feature[$position][$k];
	 					#print $fea_pos," ",$fea_win[$fea_pos],"   ";
	 					$fea_pos++;
	 				}
	 			}
	 		}	 		
	 		push @feature_win,[@fea_win];
		}
	}
	return(@feature_win);
}
return 1;
END{}